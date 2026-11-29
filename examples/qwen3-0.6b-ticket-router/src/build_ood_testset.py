#!/usr/bin/env python
"""
Build an out-of-distribution (OOD) test set: the same routing requests as the
in-distribution test set, rewritten in styles the model never saw in training.

The in-distribution test set comes from the same templated Bitext pool as the
training set, so many test tickets are near-paraphrases of training tickets.
This script rewrites each test ticket with a Bedrock model into one of several
real-world styles (long email, terse with typos, frustrated, and so on), keeping
the customer's request the same.

Gold labels are NOT taken from the rewriter. Each ticket is mapped back to its
Bitext intent, and the label is recomputed from the rewritten text with the same
rules build_dataset.py uses (intent -> tool and category; keywords -> priority;
digits -> order_id). So the OOD labels follow exactly the conventions the model
was trained on; only the wording changes.

Usage:
  python build_ood_testset.py --test ../data/test.jsonl --out ../data/test_ood.jsonl --limit 200
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from build_dataset import INTENT_MAP, build_example

STYLES = [
    "a long, rambling email with a greeting, some irrelevant background about their day or their "
    "purchase, the actual request buried in the middle, and a sign-off with a first name",
    "a terse message typed quickly on a phone: all lowercase, several typos, no punctuation, "
    "abbreviations like 'pls' and 'u'",
    "a frustrated customer who has been waiting and is annoyed, but still clearly asks for the one thing they need",
    "a very polite, formal business message from a company's office manager, with full sentences",
    "a non-native English speaker: understandable, but with unusual word order and grammar mistakes",
    "an indirect message that describes the situation and never states the request as a direct question",
]

URGENCY_WORDS = ("urgent, asap, immediately, emergency, right now, charged twice, double charged, fraud, "
                 "unauthorized, locked out, can't log, can't access, not working, broken, failed, error, "
                 "delay, late, missing, lost, wrong")

REWRITE_PROMPT = """Rewrite this customer support ticket in the style of {style}.

Rules:
- Keep exactly the same request. Don't add a second request, and don't change what the customer wants.
- Don't use any of these words or phrases unless the original ticket uses them: {urgency}.
- Don't add any numbers (no dates, prices, phone numbers, or order numbers). If the original has a
  number, keep that number exactly as it is.
- Replace placeholders in double curly braces, like {{{{Person Name}}}}, with realistic text, except
  number placeholders, which you drop.
- Reply with only the rewritten ticket text, no preamble and no quotes.

Original ticket:
{ticket}"""


def rewrite(brt, model_id, ticket, style):
    resp = brt.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": REWRITE_PROMPT.format(
            style=style, urgency=URGENCY_WORDS, ticket=ticket)}]}],
        inferenceConfig={"maxTokens": 4096},
        additionalModelRequestFields={"output_config": {"effort": "low"}},
    )
    content = resp["output"]["message"]["content"]
    return "".join(c.get("text", "") for c in content).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="../data/test.jsonl")
    ap.add_argument("--out", default="../data/test_ood.jsonl")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--rewrite-model", default="us.anthropic.claude-opus-5-5")
    ap.add_argument("--region", default="us-west-2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    import boto3
    from botocore.config import Config
    from datasets import load_dataset
    brt = boto3.client("bedrock-runtime", region_name=args.region,
                       config=Config(retries={"mode": "adaptive", "max_attempts": 10}, read_timeout=300))

    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
    intent_of = {r["instruction"].strip(): r["intent"] for r in ds}

    rows = [json.loads(l) for l in open(args.test)][: args.limit]
    tickets = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in rows]
    styles = [random.choice(STYLES) for _ in tickets]

    print(f"Rewriting {len(tickets)} tickets with {args.rewrite_model} ...")
    with ThreadPoolExecutor(args.workers) as pool:
        rewritten = list(pool.map(lambda ts: rewrite(brt, args.rewrite_model, *ts), zip(tickets, styles)))

    changed = 0
    with open(args.out, "w") as f:
        for row, ticket, new_ticket, style in zip(rows, tickets, rewritten, styles):
            intent = intent_of[ticket]
            tool, static_args, prio_rule = INTENT_MAP[intent]
            example = build_example(new_ticket, tool, static_args, prio_rule)
            changed += example["messages"][-1]["content"] != row["messages"][-1]["content"]
            example.update({"intent": intent, "style": style.split(":")[0].split(",")[0],
                            "source_ticket": ticket})
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rewritten)} tickets to {args.out} "
          f"({changed} labels differ from the original ticket's, from priority or order_id rules)")


if __name__ == "__main__":
    main()
