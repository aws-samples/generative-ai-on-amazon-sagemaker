"""Re-run Claude Haiku 5.5 with prompts that tell it the answer format, so it can be compared fairly with the 0.6B model.

Why: in the first evaluation, "Haiku + tools.json" got the tools through Bedrock's tool interface with no sentence saying the answer must be
{"tool": ..., "args": ...} JSON. In 76 of 200 answers Haiku wrote {"name": ..., "arguments": ...} as text, which the scorer does not read.
The 0.6B model was given the tool list AND that sentence in the system prompt.

Five prompt variants, all with the same 200 in-distribution tickets (one request at a time, streamed, so latency, TTFT, ITL and TPOT are measured
in the same pass) and the same 200 out-of-distribution tickets (answers only, 8 requests at a time):
  no_tools            output format only (as before)
  tools_native_format native Bedrock tools + the output-format sentence added
  tools_same_prompt   tool list as text in the system prompt + format sentence: exactly the 0.6B prompt, no native tools
  policy_native       native tools + routing policy (as before)
  policy_same_prompt  tool list as text + routing policy: exactly the 0.6B policy prompt, no native tools
Runs as a SageMaker Processing job (CPU) in us-west-2. Writes haiku_rerun.json and predictions_<variant>[_ood].jsonl.
"""
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

MODEL = "us.anthropic.claude-haiku-5-5"
REGION = os.environ.get("AWS_REGION", "us-west-2")
IN = os.environ.get("IN_DIR", "/opt/ml/processing/input")
OUT = os.environ.get("OUT_DIR", "/opt/ml/processing/output")
LIMIT = int(os.environ.get("LIMIT", "200"))
brt = boto3.client("bedrock-runtime", region_name=REGION, config=Config(retries={"mode": "adaptive", "max_attempts": 10}, read_timeout=300))
tools = json.load(open(f"{IN}/data/tools.json"))["tools"]
tools_by_name = {t["name"]: t for t in tools}
policy = ev.routing_policy(f"{IN}/train/train.jsonl")


def load(path):
    rows = [json.loads(l) for l in open(path)][:LIMIT]
    prompts = [[m for m in r["messages"] if m["role"] != "assistant"] for r in rows]
    gold = [json.loads([m for m in r["messages"] if m["role"] == "assistant"][0]["content"]) for r in rows]
    return rows, prompts, gold


def variants(prompts):
    native = ev.bedrock_request_options(MODEL, tools, "low")
    plain = ev.bedrock_request_options(MODEL, None, "low")
    return [
        ("no_tools", "Haiku 5.5", plain, [ev.with_output_format(p) for p in prompts]),
        ("tools_native_format", "Haiku 5.5 + tools.json (native tools + format sentence)", native, [ev.with_system_suffix(p, ev.OUTPUT_FORMAT) for p in prompts]),
        ("tools_same_prompt", "Haiku 5.5 + tools.json (same prompt as the 0.6B model)", plain, [ev.with_tool_schema(p, tools) for p in prompts]),
        ("policy_native", "Haiku 5.5 + tools.json + policy (native tools)", native, [ev.with_system_suffix(p, policy) for p in prompts]),
        ("policy_same_prompt", "Haiku 5.5 + tools.json + policy (same prompt as the 0.6B model)", plain,
         [ev.with_tool_schema(ev.with_system_suffix(p, policy), tools) for p in prompts]),
    ]


def request(msgs, options):
    system = [{"text": m["content"]} for m in msgs if m["role"] == "system"]
    conv = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in msgs if m["role"] in ("user", "assistant")]
    return {"modelId": MODEL, "messages": conv, **options, **({"system": system} if system else {})}


def answer(content):
    call = next((c["toolUse"] for c in content if "toolUse" in c), None)
    if call is not None:
        return json.dumps({"tool": call["name"], "args": call.get("input", {})})
    return "".join(c.get("text", "") for c in content)


def stream_one(msgs, options):
    t0 = time.perf_counter()
    resp = brt.converse_stream(**request(msgs, options))
    stamps, answer_t, usage = [], None, {}
    text, tool_name, tool_in = [], None, []
    for e in resp["stream"]:
        now = time.perf_counter()
        if "contentBlockStart" in e:
            tu = e["contentBlockStart"].get("start", {}).get("toolUse")
            if tu:
                tool_name = tu["name"]
        elif "contentBlockDelta" in e:
            d = e["contentBlockDelta"]["delta"]
            stamps.append(now)
            if answer_t is None and ("text" in d or "toolUse" in d):
                answer_t = now
            if "text" in d:
                text.append(d["text"])
            if "toolUse" in d:
                tool_in.append(d["toolUse"].get("input", ""))
        elif "metadata" in e:
            usage = e["metadata"].get("usage", {})
    t1 = time.perf_counter()
    if tool_name:
        try:
            args = json.loads("".join(tool_in) or "{}")
        except Exception:
            args = {}
        out = json.dumps({"tool": tool_name, "args": args})
    else:
        out = "".join(text)
    return out, t0, stamps, answer_t, t1, usage


def pctl(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def stats(xs):
    return {"mean": round(st.mean(xs), 2), "p50": round(pctl(xs, .5), 2), "p90": round(pctl(xs, .9), 2), "p99": round(pctl(xs, .99), 2), "n": len(xs)} if xs else None


def wrong_shape(outs):
    n = 0
    for o in outs:
        try:
            j = json.loads(o)
        except Exception:
            j = ev.extract_json(o) if hasattr(ev, "extract_json") else None
        if not (isinstance(j, dict) and "tool" in j):
            n += 1
    return n


os.makedirs(OUT, exist_ok=True)
result = {"model": MODEL, "region": REGION, "tickets": LIMIT, "variants": {}}
rows_in, prompts_in, gold_in = load(f"{IN}/split/test.jsonl")
rows_ood, prompts_ood, gold_ood = load(f"{IN}/split_ood/test.jsonl")
v_in, v_ood = variants(prompts_in), variants(prompts_ood)

for (key, label, options, mode_prompts), (_, _, _, ood_prompts) in zip(v_in, v_ood):
    print("== in-distribution, streamed:", key, flush=True)
    stream_one(mode_prompts[0], options)  # warm-up
    outs, lat, ttft, ttfa, tpot, itl, nin, nout = [], [], [], [], [], [], [], []
    for msgs in mode_prompts:
        out, t0, stamps, answer_t, t1, usage = stream_one(msgs, options)
        outs.append(out)
        lat.append(t1 - t0)
        nin.append(usage.get("inputTokens", 0))
        nout.append(usage.get("outputTokens", 0))
        if stamps:
            ttft.append((stamps[0] - t0) * 1000)
            ttfa.append(((answer_t or stamps[-1]) - t0) * 1000)
            if usage.get("outputTokens", 0) > 1:
                tpot.append(((t1 - t0) - (stamps[0] - t0)) / (usage["outputTokens"] - 1) * 1000)
            itl += [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    flags = ev.score_all(outs, gold_in, tools_by_name)
    row = ev.summarize(label, flags, lat)
    in_avg, out_avg = st.mean(nin), st.mean(nout)
    row.update(avg_input_tokens=round(in_avg, 1), avg_output_tokens=round(out_avg, 1), wrong_answer_shape=wrong_shape(outs),
               cost_per_1m_usd=round(ev.bedrock_cost_per_1m(MODEL, in_avg, out_avg), 2),
               cost_per_1m_tokens_usd=round((in_avg * 0.11 + out_avg * 0.55) / (in_avg + out_avg), 4),
               ttft_ms=stats(ttft), ttft_first_answer_ms=stats(ttfa), itl_ms_per_chunk=stats(itl), tpot_ms=stats(tpot), e2e_ms=stats([x * 1000 for x in lat]))
    print(json.dumps({k: row[k] for k in ("tool_accuracy_pct", "args_accuracy_pct", "p50_ms", "wrong_answer_shape", "cost_per_1m_usd")}), flush=True)
    with open(f"{OUT}/predictions_{key}.jsonl", "w") as f:
        for r, g, o, fl in zip(rows_in, gold_in, outs, flags):
            f.write(json.dumps({"ticket": next(m["content"] for m in r["messages"] if m["role"] == "user"), "gold": g, "prediction": o, "score": fl}) + "\n")

    print("== out-of-distribution, 8 at a time:", key, flush=True)

    def one(msgs, options=options):
        resp = brt.converse(**request(msgs, options))
        return answer(resp["output"]["message"]["content"])

    with ThreadPoolExecutor(8) as pool:
        outs_o = list(pool.map(one, ood_prompts))
    flags_o = ev.score_all(outs_o, gold_ood, tools_by_name)
    row_o = ev.summarize(label, flags_o, [0.0] * len(outs_o))
    row_o = {k: row_o[k] for k in ("tool_accuracy_pct", "args_accuracy_pct", "args_accuracy_ci95", "tool_accuracy_ci95", "valid_json_pct", "schema_valid_pct")}
    row_o["wrong_answer_shape"] = wrong_shape(outs_o)
    print(json.dumps(row_o), flush=True)
    with open(f"{OUT}/predictions_{key}_ood.jsonl", "w") as f:
        for r, g, o, fl in zip(rows_ood, gold_ood, outs_o, flags_o):
            f.write(json.dumps({"ticket": next(m["content"] for m in r["messages"] if m["role"] == "user"), "gold": g, "prediction": o, "score": fl}) + "\n")
    result["variants"][key] = {"label": label, "in_dist": row, "ood": row_o}
    json.dump(result, open(f"{OUT}/haiku_rerun.json", "w"), indent=1)
print("done", flush=True)
