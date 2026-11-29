#!/usr/bin/env python
"""
Head-to-head evaluation: fine-tuned small model (SLM) vs. base SLM vs.
off-the-shelf large models on Amazon Bedrock, on the ticket-routing test set.

Produces a scorecard with three axes that sell the demo:
  1. Quality   (tool accuracy, main-argument and priority accuracy, all-args
                accuracy, valid JSON)
  2. Latency   (p50 / p90 per request, one request at a time)
  3. Cost      (per 1M tickets, extrapolated)

Designed to run as a SageMaker training job on the same GPU instance type used
for training (see the notebook), so the SLM numbers are what that instance
delivers. It also runs locally for a quick check.

Each model gets the prompt it would get in production:
  - Fine-tuned SLM: the test-set prompt as-is (the prompt it was trained on;
    the tool schema was learned during fine-tuning, so it is not in the prompt).
  - Optional RLVR models (--rlvr-model, --sft-rlvr-model): the prompt they were trained with, read from
    prompt_mode.txt next to the model.
  - Base SLM (--base-prompts, both on by default):
      no_tools: the test-set prompt plus the output format only (no tool names).
      tools:    the test-set prompt plus the tools.json schema in the system prompt.
  - Bedrock models (--bedrock-prompts, all on by default), called directly on the
    Bedrock runtime API:
      no_tools: the test-set prompt plus the output format only; the answer is
                read from the text.
      tools:    the test-set prompt plus the tools.json schema passed as native
                tools via the Converse API toolConfig; the answer is read from the
                tool call.
      policy:   as tools, plus the routing policy written out in the system prompt
                (routing_policy()): the labeling rules the fine-tuned model learned
                from data, so the comparison is against an informed prompted model,
                not only an uninformed one.

SLM cost = instance $/hr divided by measured throughput (batched generation on
the GPU). Bedrock cost = on-demand token prices x the token counts Bedrock
reports for this run.

SageMaker channels (set in the notebook):
  - eval  -> test.jsonl and tools.json
  - model -> model.tar.gz from the training job (merged/ is extracted from it)
Results are written to SM_MODEL_DIR, so they land in the job's model.tar.gz.

Local usage:
  python evaluate.py --test ../data/test.jsonl --tools ../tools.json \
      --ft-model ../model/merged \
      --bedrock-models us.anthropic.claude-haiku-5-5,us.amazon.nova-pro-v1:0 \
      --limit 20 --out ../results
Leave out --ft-model for a baseline run before fine-tuning (base SLM and Bedrock only).

Scoring: all-args accuracy is exact (an extra or invented arg is wrong; a null
order_id equals no order_id). Schema-valid checks each call against tools.json.
Accuracies carry 95% bootstrap intervals; significance.json has paired McNemar
tests of every model against the first fine-tuned model.

Outputs:
  predictions.jsonl, scorecard.json, significance.json, error_analysis.json, routing_policy.txt,
  scorecard.html (the demo visual)
"""
import argparse
import json
import math
import os
import random
import re
import tarfile
import time

# ----------------------------- config: cost ---------------------------------
# us-west-2 on-demand prices from the AWS Pricing API (checked 2026-09-30).
# Edit these to match your region.
SLM_INSTANCE_TYPE = "ml.g5.2xlarge"
SLM_INSTANCE_USD_PER_HR = 1.515      # ml.g5.2xlarge, training and hosting
# Bedrock per-1K-token prices. Opus 5.5 is the us. cross-region profile price.
BEDROCK_PRICE = {
    "us.amazon.nova-pro-v1:0": {"in": 0.0008, "out": 0.0032},
    "us.anthropic.claude-opus-5-5": {"in": 0.0044, "out": 0.022},
    # Haiku 5.5, us. profile, standard tier, prompts up to 100K tokens (AWS Pricing API, 2026-11-03).
    "us.anthropic.claude-haiku-5-5": {"in": 0.00011, "out": 0.00055},
}
# Fallback token counts, used only if Bedrock does not report usage.
AVG_IN_TOK = 1400    # avg prompt tokens per ticket (system + tools + ticket)
AVG_OUT_TOK = 40     # avg tool-call tokens

# Claude models that reject sampling parameters and forced tool choice, and
# always think (effort sets how much).
ADAPTIVE_CLAUDE = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-haiku-5")


JSON_RE = re.compile(r"\{.*\}", re.S)


def extract_json(text):
    m = JSON_RE.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def present_args(args):
    """The args that carry a value: a null order_id means the same as no order_id."""
    if not isinstance(args, dict):
        return {}
    return {k: v for k, v in args.items() if v is not None}


def _type_ok(value, json_type):
    types = json_type if isinstance(json_type, list) else [json_type]
    return any((t == "string" and isinstance(value, str)) or (t == "null" and value is None) for t in types)


def schema_valid(pred_obj, tools_by_name):
    """True if the prediction is a call to a real tool whose args match its JSON schema:
    required args present, no unknown args, every value of the right type and in its enum."""
    if not isinstance(pred_obj, dict) or not isinstance(pred_obj.get("args"), dict):
        return False
    tool = tools_by_name.get(pred_obj.get("tool"))
    if tool is None:
        return False
    params, args = tool["parameters"], pred_obj["args"]
    props = params.get("properties", {})
    if any(k not in props for k in args):
        return False
    if any(args.get(k) is None for k in params.get("required", [])):
        return False
    for k, v in args.items():
        spec = props[k]
        if "type" in spec and not _type_ok(v, spec["type"]):
            return False
        if "enum" in spec and v not in spec["enum"]:
            return False
    return True


def score_prediction(pred_obj, gold_obj, tools_by_name=None):
    """Return dict of correctness flags. args_match is exact: same tool, same set of
    (non-null) args, same values, so an extra or invented arg fails it. With
    tools_by_name, also checks the prediction against the tool schema."""
    valid_json = isinstance(pred_obj, dict)
    tool_match = bool(valid_json and pred_obj.get("tool") == gold_obj.get("tool"))
    args_match = main_arg_match = priority_match = False
    if tool_match:
        pa = present_args(pred_obj.get("args"))
        ga = present_args(gold_obj.get("args"))
        same = lambda k: str(pa.get(k)) == str(ga.get(k))  # noqa: E731
        args_match = set(pa) == set(ga) and all(same(k) for k in ga)
        # the routing category (issue_type / reason / sentiment / interest)
        main_arg_match = all(same(k) for k in ga if k not in ("priority", "order_id"))
        priority_match = same("priority")
    flags = {"valid_json": valid_json, "tool_match": tool_match, "args_match": args_match,
             "main_arg_match": main_arg_match, "priority_match": priority_match}
    if tools_by_name is not None:
        flags["schema_valid"] = schema_valid(pred_obj, tools_by_name)
    return flags


# ----------------------------- prompts --------------------------------------
OUTPUT_FORMAT = 'Respond with a single JSON object of the form {"tool": "<tool name>", "args": {<arguments>}}.'


def with_output_format(msgs):
    """Append only the output format to the system prompt: no tool names or schema."""
    return with_system_suffix(msgs, OUTPUT_FORMAT)


def with_tool_schema(msgs, tools):
    """Append the tool schema and output format to the system prompt (base SLM)."""
    schema = json.dumps(tools, indent=1)
    extra = (
        "\n\nAvailable tools (JSON schema):\n" + schema +
        '\n\nRespond with a single JSON object of the form '
        '{"tool": "<tool name>", "args": {<arguments>}} using one of the tools above.'
    )
    out = []
    for m in msgs:
        if m["role"] == "system":
            m = {**m, "content": m["content"] + extra}
        out.append(m)
    return out


def routing_policy(train_path=None):
    """The labeling rules the fine-tuned model learned from data, written out for a
    prompted model: intent -> tool and category, the priority rules, the order_id rule,
    and (if train_path is given) one training example per tool. Built from
    build_dataset.py, so it always matches the labels."""
    from build_dataset import HIGH_KW, INTENT_MAP, ORDER_RE, URGENT_KW

    lines = ["Routing policy. Label every ticket exactly by these rules.", "",
             "Customer intent -> tool, category argument, default priority:"]
    for intent, (tool, static_args, prio) in INTENT_MAP.items():
        cat = ", ".join(f"{k}={v}" for k, v in static_args.items())
        default = "see complaint rule" if prio == "kw" else prio
        lines.append(f"- {intent.replace('_', ' ')} -> {tool}, {cat}, priority {default}")
    lines += [
        "",
        "Priority:",
        f"- 'urgent' if the ticket matches this case-insensitive regex: {URGENT_KW.pattern}",
        "- otherwise the default priority for the intent above.",
        f"- complaints: 'urgent' by the rule above, else 'high' if the ticket matches "
        f"{HIGH_KW.pattern}, else 'medium'.",
        "",
        f"order_id: only for route_to_billing, route_to_shipping and route_to_returns. It is the "
        f"first match of the regex {ORDER_RE.pattern} (digits only, no '#'). If there is no match, "
        f"leave order_id out.",
        "Use only the arguments above; don't add others.",
    ]
    if train_path and os.path.exists(train_path):
        seen = {}
        for line in open(train_path):
            row = json.loads(line)
            seen.setdefault(row["label_tool"], row)
        lines += ["", "Examples:"]
        for row in seen.values():
            ticket = next(m["content"] for m in row["messages"] if m["role"] == "user")
            answer = row["messages"][-1]["content"]
            lines.append(f"Ticket: {ticket}\nTool call: {answer}")
    return "\n".join(lines)


def with_system_in_user(msgs):
    """Move the system instruction into the first user turn (the layout serverless SFT was trained on)."""
    system = " ".join(m["content"] for m in msgs if m["role"] == "system")
    turns = [m for m in msgs if m["role"] != "system"]
    turns[0] = {**turns[0], "content": system + "\n\n" + turns[0]["content"]} if system else turns[0]
    return turns


def with_system_suffix(msgs, text):
    """Append text to the system prompt."""
    return [{**m, "content": m["content"] + "\n\n" + text} if m["role"] == "system" else m for m in msgs]


def bedrock_tool_config(tools):
    return {
        "tools": [{"toolSpec": {"name": t["name"],
                                "description": t["description"],
                                "inputSchema": {"json": t["parameters"]}}}
                  for t in tools],
    }


def bedrock_request_options(model_id, tools, effort):
    """Converse options. tools=None sends no toolConfig: the model answers in text."""
    options = {"toolConfig": bedrock_tool_config(tools)} if tools else {}
    if any(name in model_id for name in ADAPTIVE_CLAUDE):
        # No temperature and no forced tool choice on these models: tool choice
        # stays auto and the system prompt asks for exactly one tool call.
        # Thinking is always on; effort sets its depth. maxTokens leaves room
        # for thinking before the answer.
        return {**options,
                "inferenceConfig": {"maxTokens": 4096},
                "additionalModelRequestFields": {"output_config": {"effort": effort}}}
    if tools:
        options["toolConfig"]["toolChoice"] = {"any": {}}   # must call one tool
    return {**options, "inferenceConfig": {"maxTokens": 256, "temperature": 0.0}}


# ----------------------------- runners --------------------------------------
def resolve_ft_model(path, dest="/tmp/ft_model"):
    """Accept a model dir, a dir holding model.tar.gz (SageMaker channel), or the tarball."""
    tarball = path
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "config.json")):
            return path
        if os.path.exists(os.path.join(path, "adapter_config.json")):
            return path   # a LoRA adapter dir: load_local attaches it to its base model, unmerged
        if os.path.isdir(os.path.join(path, "merged")):
            return os.path.join(path, "merged")
        tarball = os.path.join(path, "model.tar.gz")
    print(f"Extracting merged/ from {tarball} ...")
    with tarfile.open(tarball) as tar:
        members = [m for m in tar.getmembers() if m.name.lstrip("./").startswith("merged/")]
        tar.extractall(dest, members=members)
    return os.path.join(dest, "merged")


def load_local(model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"   # batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    adapter_cfg = os.path.join(model_dir, "adapter_config.json")
    if os.path.exists(adapter_cfg) and not os.path.exists(os.path.join(model_dir, "config.json")):
        # LoRA adapter kept separate from the base weights. Merging into bf16 weights rounds away
        # updates smaller than the bf16 step, so the unmerged adapter is the exact trained model.
        from peft import PeftModel
        base_id = json.load(open(adapter_cfg))["base_model_name_or_path"]
        model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(model, model_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return tok, model


def generate(tok, model, batch, max_new_tokens):
    import torch
    # Thinking off, as in training: the answer is the tool call. Templates without
    # the flag (e.g. Qwen2.5) ignore it.
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in batch]
    inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
    # Stop at either end-of-turn token. A saved generation_config.json can list only <|endoftext|>, which
    # makes the model write <|im_end|>, a newline and <|endoftext|> (two tokens past the answer).
    stop_ids = [i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
                if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, **({"eos_token_id": stop_ids} if stop_ids else {}))
    return tok.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def run_local(model_dir, prompts, max_new_tokens=128, throughput_batch=32):
    """Returns outputs, per-request latencies, and throughput (requests/sec)."""
    import torch
    tok, model = load_local(model_dir)
    generate(tok, model, prompts[:1], max_new_tokens)   # warm-up (CUDA init, kernels)

    # Latency: one request at a time, as an online endpoint would serve it.
    outs, lat = [], []
    for msgs in prompts:
        t0 = time.time()
        outs += generate(tok, model, [msgs], max_new_tokens)
        lat.append(time.time() - t0)

    # Throughput: batched generation, which sets the GPU cost per ticket.
    # Long prompts (e.g. with tools.json) may not fit at the requested batch size:
    # on OOM, halve the batch and restart the timing.
    rps = len(lat) / sum(lat)
    batch = throughput_batch if torch.cuda.is_available() else 1
    while batch > 1:
        try:
            t0 = time.time()
            for i in range(0, len(prompts), batch):
                generate(tok, model, prompts[i:i + batch], max_new_tokens)
            rps = len(prompts) / (time.time() - t0)
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch //= 2
            print(f"  CUDA OOM in throughput pass; retrying with batch {batch}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outs, lat, rps


def run_bedrock(model_id, prompts, tools, region, effort):
    """Returns outputs (as {"tool", "args"} JSON strings), latencies, and token usage."""
    import boto3
    from botocore.config import Config
    brt = boto3.client("bedrock-runtime", region_name=region,
                       config=Config(retries={"mode": "adaptive", "max_attempts": 10}, read_timeout=300))
    options = bedrock_request_options(model_id, tools, effort)

    def call(msgs):
        system = [{"text": m["content"]} for m in msgs if m["role"] == "system"]
        conv = [{"role": m["role"], "content": [{"text": m["content"]}]}
                for m in msgs if m["role"] in ("user", "assistant")]
        kwargs = {"system": system} if system else {}
        return brt.converse(modelId=model_id, messages=conv, **options, **kwargs)

    call(prompts[0])   # warm-up (connection setup), not timed
    outs, lat, usage = [], [], []
    for msgs in prompts:
        t0 = time.time()
        resp = call(msgs)
        lat.append(time.time() - t0)
        usage.append(resp.get("usage", {}))
        content = resp["output"]["message"]["content"]
        tool_call = next((c["toolUse"] for c in content if "toolUse" in c), None)
        if tool_call is not None:
            outs.append(json.dumps({"tool": tool_call["name"], "args": tool_call.get("input", {})}))
        else:
            outs.append("".join(c.get("text", "") for c in content))
    return outs, lat, usage


# ----------------------------- cost -----------------------------------------
def slm_cost_per_1m(rps):
    hrs = 1_000_000 / rps / 3600.0
    return hrs * SLM_INSTANCE_USD_PER_HR


def bedrock_cost_per_1m(model_id, in_tok=AVG_IN_TOK, out_tok=AVG_OUT_TOK):
    p = BEDROCK_PRICE.get(model_id)
    if p is None:
        print(f"  [warn] no price for {model_id} in BEDROCK_PRICE; cost shown as 0")
        return 0.0
    return (in_tok / 1000 * p["in"] + out_tok / 1000 * p["out"]) * 1_000_000


# ----------------------------- main -----------------------------------------
def pct(x):
    return round(100.0 * x, 1)


def bootstrap_ci(hits, n_boot=2000, seed=0):
    """95% bootstrap confidence interval of a hit rate, in percent."""
    n = len(hits)
    if not n:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(sum(hits[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [pct(means[int(0.025 * n_boot)]), pct(means[int(0.975 * n_boot) - 1])]


def mcnemar_p(hits_a, hits_b):
    """Exact two-sided McNemar test on paired hits: is model A's accuracy different
    from model B's on the same tickets? Uses only the tickets where they disagree."""
    a_only = sum(a and not b for a, b in zip(hits_a, hits_b))
    b_only = sum(b and not a for a, b in zip(hits_a, hits_b))
    k, n = min(a_only, b_only), a_only + b_only
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score_all(preds, gold, tools_by_name):
    return [score_prediction(extract_json(p), g, tools_by_name) for p, g in zip(preds, gold)]


def summarize(name, flags, lat):
    n = len(flags)
    share = lambda key: pct(sum(f[key] for f in flags) / n)  # noqa: E731
    lat_sorted = sorted(lat)
    p50 = lat_sorted[int(0.5 * n)] if n else 0
    p90 = lat_sorted[int(0.9 * n)] if n else 0
    return {
        "model": name,
        "tool_accuracy_pct": share("tool_match"),
        "main_arg_accuracy_pct": share("main_arg_match"),
        "priority_accuracy_pct": share("priority_match"),
        "args_accuracy_pct": share("args_match"),
        "args_accuracy_ci95": bootstrap_ci([f["args_match"] for f in flags]),
        "tool_accuracy_ci95": bootstrap_ci([f["tool_match"] for f in flags]),
        "valid_json_pct": share("valid_json"),
        "schema_valid_pct": share("schema_valid"),
        "p50_ms": round(p50 * 1000, 1),
        "p90_ms": round(p90 * 1000, 1),
    }


def significance(flags_by_model, ref):
    """Paired McNemar tests of every model against the reference model (the first
    fine-tuned model, or the base SLM in a baseline run), on tool accuracy and
    all-args accuracy."""
    out = []
    for name, flags in flags_by_model.items():
        if name == ref:
            continue
        row = {"model": name, "vs": ref}
        for key in ("tool_match", "args_match"):
            p = mcnemar_p([f[key] for f in flags_by_model[ref]], [f[key] for f in flags])
            row[f"{key}_p"] = float(f"{p:.2g}")
        out.append(row)
    return out



def error_analysis(rows, gold, predictions, names, tools_by_name, top=5, n_examples=3):
    """Why each model picks the wrong tool. Groups wrong-tool predictions into confusions
    (gold tool -> predicted tool) and, for each, lists the Bitext intents behind it, the
    labeling rule those intents follow (build_dataset.INTENT_MAP), both tools'
    descriptions, and example tickets. A confusion that repeats on one intent is
    usually a labeling convention the tool descriptions don't state, not a random miss."""
    from build_dataset import INTENT_MAP

    totals = {}   # test tickets per intent, so "wrong 8 of 8" reads as a pattern
    for r in rows:
        totals[r.get("intent", "unknown")] = totals.get(r.get("intent", "unknown"), 0) + 1
    out = []
    for key, outs in predictions.items():
        groups = {}
        n_wrong = 0
        for r, g, o in zip(rows, gold, outs):
            p = extract_json(o)
            pred_tool = p.get("tool") if isinstance(p, dict) else None
            if pred_tool == g["tool"]:
                continue
            n_wrong += 1
            grp = groups.setdefault((g["tool"], pred_tool or "(no valid call)"), {"count": 0, "intents": {}, "examples": []})
            grp["count"] += 1
            intent = r.get("intent", "unknown")
            grp["intents"][intent] = grp["intents"].get(intent, 0) + 1
            ticket = next(m["content"] for m in r["messages"] if m["role"] == "user")
            grp["examples"].append({"ticket": ticket, "intent": intent})
        confusions = []
        for (gold_tool, pred_tool), grp in sorted(groups.items(), key=lambda kv: -kv[1]["count"])[:top]:
            intents = [{"intent": i, "wrong": c, "of": totals[i],
                        "rule": (f"{i} -> {INTENT_MAP[i][0]} "
                                 + " ".join(f"{k}={v}" for k, v in INTENT_MAP[i][1].items()))
                        if i in INTENT_MAP else None}
                       for i, c in sorted(grp["intents"].items(), key=lambda kv: -kv[1])]
            confusions.append({
                "gold_tool": gold_tool, "predicted_tool": pred_tool, "count": grp["count"],
                "share_of_tool_errors_pct": pct(grp["count"] / n_wrong),
                "intents": intents,
                "gold_tool_description": tools_by_name.get(gold_tool, {}).get("description"),
                "predicted_tool_description": tools_by_name.get(pred_tool, {}).get("description"),
                # the shortest tickets, which show the request without a long email around it
                "examples": sorted(grp["examples"], key=lambda e: len(e["ticket"]))[:n_examples],
            })
        out.append({"model": names[key], "tool_errors": n_wrong, "confusions": confusions})
    return out

def main():
    sm_eval = os.environ.get("SM_CHANNEL_EVAL")
    ap = argparse.ArgumentParser()
    # Underscore spellings too, since SageMaker passes hyperparameters as --key value.
    ap.add_argument("--test", default=os.path.join(sm_eval, "test.jsonl") if sm_eval else None)
    ap.add_argument("--tools", default=os.path.join(sm_eval, "tools.json") if sm_eval else "../tools.json",
                    help="tool schema given to the baselines")
    ap.add_argument("--ft-model", "--ft_model", default=os.environ.get("SM_CHANNEL_MODEL"),
                    help="merged fine-tuned model dir, or a dir/tarball holding model.tar.gz")
    ap.add_argument("--rlvr-model", "--rlvr_model", default=os.environ.get("SM_CHANNEL_RLVR"),
                    help="RLVR-only model (trained with RLVR from the base model); optional")
    ap.add_argument("--sft-rlvr-model", "--sft_rlvr_model", default=os.environ.get("SM_CHANNEL_SFT_RLVR"),
                    help="SFT + RLVR model (trained with RLVR from the SFT model); optional")
    ap.add_argument("--base-model", "--base_model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--skip-base", "--skip_base", type=int, default=0, help="1 = skip the base SLM")
    ap.add_argument("--base-prompts", "--base_prompts", default="no_tools,tools",
                    help="comma-separated base SLM prompt modes: no_tools (output format only) "
                         "and/or tools (tools.json schema in the system prompt)")
    ap.add_argument("--bedrock-models", "--bedrock_models", "--bedrock-model",
                    default="us.anthropic.claude-haiku-5-5", help="comma-separated Bedrock model IDs, or none")
    ap.add_argument("--bedrock-prompts", "--bedrock_prompts", default="no_tools,tools,policy",
                    help="comma-separated Bedrock prompt modes: no_tools (output format only, no toolConfig), "
                         "tools (tools.json as native tools; zero_shot is an alias), and/or policy "
                         "(tools + written routing policy + one example per tool)")
    ap.add_argument("--train", default=os.path.join(sm_eval, "train.jsonl") if sm_eval else "../data/train.jsonl",
                    help="training set, used only to pick the policy prompt's examples")
    ap.add_argument("--effort", default="low", help="effort for Claude models that take it")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"))
    ap.add_argument("--throughput-batch", "--throughput_batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--test-label", "--test_label", default="held-out test tickets",
                    help="how the scorecard caption describes the test set")
    ap.add_argument("--out", default=os.environ.get("SM_MODEL_DIR", "../results"))
    args = ap.parse_args()
    # Without a fine-tuned model this is a baseline run (base SLM and Bedrock only)
    if not args.test:
        ap.error("--test is required outside SageMaker")

    import torch
    instance_type = os.environ.get("SM_CURRENT_INSTANCE_TYPE", SLM_INSTANCE_TYPE)
    hardware = (f"{instance_type} ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available()
                else "CPU (latency not representative of a GPU instance)")
    print("SLM hardware:", hardware)

    os.makedirs(args.out, exist_ok=True)
    tools = json.load(open(args.tools))["tools"]
    tools_by_name = {t["name"]: t for t in tools}
    rows = [json.loads(l) for l in open(args.test)][: args.limit]
    prompts = [[m for m in r["messages"] if m["role"] != "assistant"] for r in rows]
    gold = [json.loads([m for m in r["messages"] if m["role"] == "assistant"][0]["content"]) for r in rows]
    print(f"Scoring {len(rows)} test tickets")

    # predictions and flags are keyed by a short model key; names maps it to the scorecard name
    results, predictions, flags_by_key, names = [], {}, {}, {}

    def record(key, name, out, lat, **extra):
        predictions[key], names[key] = out, name
        flags_by_key[key] = score_all(out, gold, tools_by_name)
        results.append({**summarize(name, flags_by_key[key], lat), **extra})

    def parse_modes(flag, value, choices, aliases=None):
        modes = [(aliases or {}).get(m.strip(), m.strip()) for m in value.split(",") if m.strip()]
        unknown = set(modes) - set(choices)
        if unknown:
            ap.error(f"unknown {flag} {sorted(unknown)}; choose from {sorted(choices)}")
        return modes

    # Check both mode lists before running anything
    base_modes = parse_modes("--base-prompts", args.base_prompts, ("no_tools", "tools", "policy"))
    bedrock_modes = parse_modes("--bedrock-prompts", args.bedrock_prompts, ("no_tools", "tools", "policy"),
                                {"zero_shot": "tools"})

    # Model size for the scorecard names, from the base model ID (e.g. Qwen3.5-4B -> 4B)
    size = re.search(r"(\d+(?:\.\d+)?)[Bb]\b", args.base_model)
    size = f"{size.group(1)}B" if size else "SLM"

    # Fine-tuned models: (key, scorecard name, model path). Each gets the prompt it
    # was trained with: RLVR training writes prompt_mode.txt next to the merged model.
    tuned = [("fine_tuned", f"Fine-tuned SLM ({size})", args.ft_model),
             ("rlvr", f"RLVR SLM ({size})", args.rlvr_model),
             ("sft_rlvr", f"SFT + RLVR SLM ({size})", args.sft_rlvr_model)]
    for key, name, path in tuned:
        if not path:
            continue
        model_dir = resolve_ft_model(path, dest=f"/tmp/{key}")
        mode_file = os.path.join(model_dir, "prompt_mode.txt")
        prompt_mode = open(mode_file).read().strip() if os.path.exists(mode_file) else "trained"
        print(f"Running {name} (prompt: {prompt_mode})...")
        if prompt_mode == "tool_schema":
            model_prompts = [with_tool_schema(p, tools) for p in prompts]
        elif prompt_mode == "folded":
            # serverless SFT: the system instruction was moved into the user turn in the training data
            model_prompts = [with_system_in_user(p) for p in prompts]
        else:
            model_prompts = prompts
        out, lat, rps = run_local(model_dir, model_prompts, throughput_batch=args.throughput_batch)
        record(key, name, out, lat, prompt=prompt_mode, throughput_rps=round(rps, 1),
               cost_per_1m_usd=round(slm_cost_per_1m(rps), 2))

    # Base SLM prompt modes: (key, scorecard name, prompts)
    policy = routing_policy(args.train)
    base_variants = {
        "no_tools": ("base_no_tools", f"Base SLM ({size}, no tools.json)", [with_output_format(p) for p in prompts]),
        "tools": ("base", f"Base SLM ({size}, tools.json)", [with_tool_schema(p, tools) for p in prompts]),
        # tool schema plus the written routing policy and one example per tool: the Haiku "policy" prompt
        "policy": ("base_policy", f"Base SLM ({size}, tools.json + policy)",
                   [with_tool_schema(with_system_suffix(p, policy), tools) for p in prompts]),
    }
    if not args.skip_base:
        for mode in base_modes:
            key, name, base_prompts = base_variants[mode]
            print(f"Running {name}...")
            base_out, base_lat, base_rps = run_local(args.base_model, base_prompts,
                                                     throughput_batch=args.throughput_batch)
            record(key, name, base_out, base_lat, prompt=mode,
                   throughput_rps=round(base_rps, 1), cost_per_1m_usd=round(slm_cost_per_1m(base_rps), 2))

    # Bedrock prompt modes: (key suffix, name suffix, prompts, tools sent as toolConfig).
    # no_tools = output format only; tools = test prompt + native tools; policy = also the
    # written routing policy and one example per tool, i.e. the rules the SLM learned.
    bedrock_variants = {
        "no_tools": ("__no_tools", "no tools.json", [with_output_format(p) for p in prompts], None),
        "tools": ("", "tools.json", prompts, tools),
        "policy": ("__policy", "tools.json + policy", [with_system_suffix(p, policy) for p in prompts], tools),
    }
    for model_id in [m.strip() for m in args.bedrock_models.split(",") if m.strip().lower() not in ("", "none")]:
        for mode in bedrock_modes:
            key_suffix, label, mode_prompts, mode_tools = bedrock_variants[mode]
            key, name = model_id + key_suffix, f"Bedrock: {model_id} ({label})"
            print(f"Running {model_id} on Bedrock ({label})...")
            try:
                br_out, br_lat, br_usage = run_bedrock(model_id, mode_prompts, mode_tools,
                                                       args.region, args.effort)
            except Exception as e:  # noqa
                print(f"  [warn] {model_id} ({mode}) skipped: {e}")
                continue
            in_toks = [u["inputTokens"] for u in br_usage if "inputTokens" in u]
            out_toks = [u["outputTokens"] for u in br_usage if "outputTokens" in u]
            in_avg = sum(in_toks) / len(in_toks) if in_toks else AVG_IN_TOK
            out_avg = sum(out_toks) / len(out_toks) if out_toks else AVG_OUT_TOK
            print(f"  avg tokens/ticket: {in_avg:.0f} in, {out_avg:.0f} out")
            record(key, name, br_out, br_lat, prompt=mode, throughput_rps=None,
                   cost_per_1m_usd=round(bedrock_cost_per_1m(model_id, in_avg, out_avg), 2),
                   avg_input_tokens=round(in_avg), avg_output_tokens=round(out_avg))

    ref = next(iter(flags_by_key), None)
    sig = significance({names[k]: v for k, v in flags_by_key.items()}, names[ref]) if ref else []

    with open(os.path.join(args.out, "predictions.jsonl"), "w") as f:
        for i, (r, g) in enumerate(zip(rows, gold)):
            user = next(m["content"] for m in r["messages"] if m["role"] == "user")
            rec = {"ticket": user, "gold": g}
            for key, outs in predictions.items():
                rec[key] = outs[i]
                rec[f"{key}_score"] = flags_by_key[key][i]
            f.write(json.dumps(rec) + "\n")
    with open(os.path.join(args.out, "scorecard.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "significance.json"), "w") as f:
        json.dump(sig, f, indent=2)
    with open(os.path.join(args.out, "routing_policy.txt"), "w") as f:
        f.write(policy)
    errors = error_analysis(rows, gold, predictions, names, tools_by_name)
    with open(os.path.join(args.out, "error_analysis.json"), "w") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)
    render_html(results, sig, errors, os.path.join(args.out, "scorecard.html"), hardware, len(rows), args.effort,
                args.test_label)
    print("\nScorecard:")
    for r in results:
        print(r)
    print("\nPaired McNemar tests vs. the first model:")
    for r in sig:
        print(r)


def render_html(results, sig, errors, path, hardware, n, effort, test_label):
    p_of = {r["model"]: r for r in sig}

    def args_cell(r):
        lo, hi = r["args_accuracy_ci95"]
        p = p_of.get(r["model"], {}).get("args_match_p")
        p_txt = "" if p is None else f"<br><span class='ci'>p={p:.2g} vs. {sig[0]['vs']}</span>"
        return f"<td>{r['args_accuracy_pct']}%<br><span class='ci'>[{lo}, {hi}]</span>{p_txt}</td>"

    rows = "".join(
        f"<tr><td style='text-align:left'>{r['model']}</td>"
        f"<td>{r['tool_accuracy_pct']}%</td><td>{r['main_arg_accuracy_pct']}%</td>"
        f"<td>{r['priority_accuracy_pct']}%</td>{args_cell(r)}"
        f"<td>{r['schema_valid_pct']}%</td><td>{r['p50_ms']}</td><td>{r['p90_ms']}</td>"
        f"<td>${r['cost_per_1m_usd']:,}</td></tr>"
        for r in results
    )
    html = f"""<!doctype html><html><head><meta charset='utf-8'>
<title>Ticket Router — Head-to-Head Scorecard</title>
<style>
 body{{font-family:'Amazon Ember',Arial,sans-serif;background:#1a1a19;color:#ffffff;padding:32px;color-scheme:dark}}
 h1{{color:#ffffff}} .accent{{color:#FF9900}}
 table{{border-collapse:collapse;width:100%;margin-top:16px;font-size:14px}}
 th,td{{border:1px solid #383835;padding:10px;text-align:center}}
 th{{background:#2c2c2a;color:#ffffff}} td:first-child{{font-weight:bold}}
 tr:nth-child(even){{background:#222221}}
 .ci{{font-size:11px;color:#c3c2b7}}
 h2{{margin-top:40px}} h3{{margin:24px 0 8px;color:#FF9900}}
 .note,.desc{{font-size:13px;color:#c3c2b7;line-height:1.5}} .conf{{border:1px solid #383835;padding:12px 16px;margin:10px 0}}
 .conf ul{{margin:6px 0;font-size:13px}} code{{color:#ffffff;background:#2c2c2a;padding:1px 4px}}
 caption{{caption-side:bottom;font-size:12px;color:#c3c2b7;padding-top:8px;text-align:left;line-height:1.5}}
</style></head><body>
<h1>Ticket Router: <span class='accent'>Fine-tuned SLM</span> vs. Off-the-shelf LLM</h1>
<table>
<tr><th>Model</th><th>Tool Acc.</th><th>Category Acc.</th><th>Priority Acc.</th><th>All Args Acc.</th>
<th>Schema-valid</th><th>p50 (ms)</th><th>p90 (ms)</th><th>Cost / 1M</th></tr>
{rows}
<caption>{n} {test_label}. SLMs run on {hardware}; Bedrock models are direct Converse API calls
(Claude at effort "{effort}"). Latency is one request at a time. Fine-tuned SLM uses its trained prompt
(tool schema learned in training). "no tools.json" rows get only the output format, no tool names or schema;
"tools.json" rows get the schema (base SLM: in its system prompt; Bedrock: as native tools); "tools.json + policy"
rows also get the written routing policy and one example per tool (routing_policy.txt). All args = exact match, extra args count as wrong; brackets are 95% bootstrap intervals,
p is a paired McNemar test. Schema-valid = a real tool with args matching its JSON schema.
SLM cost = instance price / measured batched throughput; Bedrock cost = on-demand
token prices x measured tokens. Edit pricing constants in evaluate.py.</caption>
</table>
{render_errors(errors)}
</body></html>"""
    with open(path, "w") as f:
        f.write(html)



def render_errors(errors):
    """HTML section: each model's most common wrong-tool confusions, with the intents
    behind them, the labeling rule, both tool descriptions, and example tickets."""
    from html import escape

    parts = ["<h2>Why models pick the wrong tool</h2>",
             "<p class='note'>Wrong-tool predictions grouped by (gold tool &rarr; predicted tool). "
             "<b>Rule</b> is the labeling convention from build_dataset.py. When a confusion repeats on one "
             "intent and the gold tool's description doesn't mention that intent, the model is following the "
             "descriptions, and the label follows a convention that only the fine-tuned model learned from data.</p>"]
    for m in errors:
        if not m["confusions"]:
            continue
        parts.append(f"<h3>{escape(m['model'])}: {m['tool_errors']} wrong-tool predictions</h3>")
        for c in m["confusions"]:
            intents = "".join(
                f"<li>{escape(i['intent'])}: wrong {i['wrong']} of {i['of']}"
                + (f" &mdash; rule: <code>{escape(i['rule'])}</code>" if i["rule"] else "") + "</li>"
                for i in c["intents"])
            examples = "".join(f"<li>&ldquo;{escape(e['ticket'])}&rdquo;</li>" for e in c["examples"])
            parts.append(
                f"<div class='conf'><b>{escape(c['gold_tool'])} &rarr; {escape(c['predicted_tool'])}</b>: "
                f"{c['count']} tickets ({c['share_of_tool_errors_pct']}% of this model's tool errors)"
                f"<ul>{intents}</ul>"
                f"<div class='desc'>Gold tool says: {escape(c['gold_tool_description'] or '-')}<br>"
                f"Predicted tool says: {escape(c['predicted_tool_description'] or 'not a tool in tools.json')}</div>"
                f"<div class='desc'>Examples:</div><ul class='ex'>{examples}</ul></div>")
    return "\n".join(parts)


if __name__ == "__main__":
    main()
