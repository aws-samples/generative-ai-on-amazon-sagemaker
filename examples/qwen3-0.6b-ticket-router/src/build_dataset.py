#!/usr/bin/env python
"""
Build a tool-calling training dataset for the customer support ticket router
from the Bitext customer-support dataset.

Bitext dataset: bitext/Bitext-customer-support-llm-chatbot-training-dataset
  ~27K utterances, 27 intents, 10 categories. Fields include: instruction (the
  customer utterance), category, intent.

This script:
  1. Loads Bitext from the HuggingFace hub.
  2. Maps each Bitext intent -> one of our routing tools + a rule for the
     structured args (issue_type / severity / sentiment / priority, etc.).
  3. Emits chat-formatted examples where the assistant turn is a JSON tool call
     that conforms to tools.json.
  4. Drops duplicate tickets, then splits 80/10/10 train/val/test and writes JSONL to an output dir.

Usage:
  python build_dataset.py --out ../data --n 4000
  python build_dataset.py --out ../data --n 4000 --synth-labels   # (optional) teacher relabel hook

Notes:
  - No PII: Bitext is synthetic-realistic, safe for demos.
  - The args here are derived deterministically from the intent + light keyword
    rules so the demo is reproducible without a teacher model. The --synth-labels
    flag is a stub where you can plug a Bedrock/Nova teacher call to enrich args.
"""
import argparse
import json
import os
import random
import re

# ---- Bitext intent -> (tool, static args, priority rule) -------------------
# Priority rule: 'kw' means derive from urgency keywords, else fixed value.
INTENT_MAP = {
    # Billing / payments
    "get_invoice":            ("route_to_billing", {"issue_type": "invoice_question"}, "low"),
    "check_invoice":          ("route_to_billing", {"issue_type": "invoice_question"}, "low"),
    "get_refund":             ("route_to_billing", {"issue_type": "refund_request"}, "medium"),
    "track_refund":           ("route_to_billing", {"issue_type": "refund_request"}, "medium"),
    "check_refund_policy":    ("route_to_billing", {"issue_type": "refund_request"}, "low"),
    "payment_issue":          ("route_to_billing", {"issue_type": "payment_failed"}, "high"),
    "check_payment_methods":  ("route_to_billing", {"issue_type": "other"}, "low"),
    # Cancellation / returns
    "cancel_order":           ("route_to_returns", {"issue_type": "cancel_order"}, "high"),
    "change_order":           ("route_to_returns", {"issue_type": "exchange"}, "medium"),
    "complaint":              ("route_to_feedback", {"sentiment": "complaint"}, "kw"),
    "review":                 ("route_to_feedback", {"sentiment": "praise"}, "low"),
    # Shipping / delivery
    "delivery_options":       ("route_to_shipping", {"issue_type": "change_shipping"}, "low"),
    "delivery_period":        ("route_to_shipping", {"issue_type": "tracking_request"}, "low"),
    "track_order":            ("route_to_shipping", {"issue_type": "tracking_request"}, "medium"),
    "change_shipping_address":("route_to_shipping", {"issue_type": "wrong_address"}, "medium"),
    "set_up_shipping_address":("route_to_shipping", {"issue_type": "other"}, "low"),
    # Account / security
    "recover_password":       ("route_to_account_security", {"issue_type": "password_reset"}, "high"),
    "registration_problems":  ("route_to_account_security", {"issue_type": "account_locked"}, "high"),
    "switch_account":         ("route_to_account_management", {"issue_type": "update_profile"}, "low"),
    "edit_account":           ("route_to_account_management", {"issue_type": "update_profile"}, "low"),
    "delete_account":         ("route_to_account_management", {"issue_type": "cancel_service"}, "medium"),
    "create_account":         ("route_to_account_management", {"issue_type": "general_inquiry"}, "low"),
    # Subscriptions / plans
    "newsletter_subscription":("route_to_account_management", {"issue_type": "add_service"}, "low"),
    # Contact / general
    "contact_customer_service":("escalate_to_human", {"reason": "ambiguous"}, "medium"),
    "contact_human_agent":    ("escalate_to_human", {"reason": "ambiguous"}, "medium"),
    # Sales / pre-sales
    "place_order":            ("route_to_sales", {"interest": "new_purchase"}, "medium"),
    "check_cancellation_fee": ("route_to_billing", {"issue_type": "other"}, "low"),
}

URGENT_KW = re.compile(r"\b(urgent|asap|immediately|emergency|right now|charged twice|double charged|fraud|unauthori[sz]ed|locked out|can't (log|access))\b", re.I)
HIGH_KW = re.compile(r"\b(not working|broken|failed|error|delay|late|missing|lost|wrong)\b", re.I)
ORDER_RE = re.compile(r"#?\b(\d{4,8})\b")

SYSTEM_PROMPT = (
    "You are a customer support ticket router. Read the incoming ticket and respond "
    "with exactly one tool call (JSON) that routes it to the correct downstream handler "
    "with structured arguments. Respond with only the JSON tool call, nothing else."
)


def derive_priority(text, rule):
    if rule != "kw":
        # still upgrade to urgent if clearly urgent
        if URGENT_KW.search(text):
            return "urgent"
        return rule
    if URGENT_KW.search(text):
        return "urgent"
    if HIGH_KW.search(text):
        return "high"
    return "medium"


def maybe_order_id(text):
    m = ORDER_RE.search(text)
    return m.group(1) if m else None


def normalize_ticket(text):
    """Lowercase, punctuation and extra whitespace removed: two tickets that differ only
    in those are the same ticket for deduplication."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def build_example(utterance, tool, static_args, prio_rule):
    args = dict(static_args)
    args["priority"] = derive_priority(utterance, prio_rule)
    # attach order_id where the tool schema supports it
    if tool in ("route_to_billing", "route_to_shipping", "route_to_returns"):
        oid = maybe_order_id(utterance)
        if oid:
            args["order_id"] = oid
    tool_call = {"tool": tool, "args": args}
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": utterance.strip()},
            {"role": "assistant", "content": json.dumps(tool_call, ensure_ascii=False)},
        ],
        "label_tool": tool,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data")
    ap.add_argument("--n", type=int, default=4000, help="target number of examples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synth-labels", action="store_true",
                    help="stub: enrich args with a teacher model (Bedrock/Nova)")
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    from datasets import load_dataset
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")

    examples = []
    skipped_intents = set()
    seen = set()
    n_dupes = 0
    for row in ds:
        intent = (row.get("intent") or "").strip()
        utt = (row.get("instruction") or "").strip()
        if not utt or intent not in INTENT_MAP:
            if intent and intent not in INTENT_MAP:
                skipped_intents.add(intent)
            continue
        # Bitext repeats many utterances; keep one copy so no ticket lands in both train and test
        key = normalize_ticket(utt)
        if key in seen:
            n_dupes += 1
            continue
        seen.add(key)
        tool, static_args, prio = INTENT_MAP[intent]
        example = build_example(utt, tool, static_args, prio)
        example["intent"] = intent   # kept so the eval can explain errors by intent
        examples.append(example)

    print(f"dropped {n_dupes} duplicate tickets (same text after normalizing case, punctuation, spaces)")
    random.shuffle(examples)
    if args.n and len(examples) > args.n:
        examples = examples[: args.n]

    # optional teacher relabel hook
    if args.synth_labels:
        print("[synth-labels] stub — plug a Bedrock/Nova teacher call here to enrich args.")

    n = len(examples)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train": examples[:n_train],
        "val": examples[n_train:n_train + n_val],
        "test": examples[n_train + n_val:],
    }
    for name, rows in splits.items():
        path = os.path.join(args.out, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows):5d} -> {path}")

    # distribution report
    from collections import Counter
    dist = Counter(e["label_tool"] for e in examples)
    print("\nTool distribution:")
    for tool, c in dist.most_common():
        print(f"  {tool:28s} {c:5d} ({100*c/n:.1f}%)")
    if skipped_intents:
        print(f"\nUnmapped Bitext intents (not used): {sorted(skipped_intents)}")


if __name__ == "__main__":
    main()
