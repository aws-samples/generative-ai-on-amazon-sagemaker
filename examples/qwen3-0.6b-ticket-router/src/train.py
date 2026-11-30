#!/usr/bin/env python
"""
SageMaker Training Job entry point: LoRA/QLoRA SFT of a small instruct model
(default Qwen3-0.6B) for tool-call ticket routing.

Runs inside a HuggingFace/PyTorch DLC. Reads chat-formatted JSONL from the
SageMaker input channels, fine-tunes with trl SFTTrainer + PEFT LoRA, and
writes the adapter (and optionally a merged model) to /opt/ml/model.

SageMaker channels (set via estimator.fit):
  - train -> /opt/ml/input/data/train/train.jsonl
  - val   -> /opt/ml/input/data/val/val.jsonl

Key hyperparameters are passed as CLI args (SageMaker maps estimator
hyperparameters to argv).

Metric regex (add to the estimator so loss shows in the console):
  [{"Name": "train:loss", "Regex": "'loss': ([0-9\\.]+)"},
   {"Name": "eval:loss",  "Regex": "'eval_loss': ([0-9\\.]+)"}]
"""
import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--per_device_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--use_qlora", type=int, default=1, help="1=4-bit QLoRA, 0=LoRA fp16")
    p.add_argument("--merge_adapter", type=int, default=1, help="also save merged fp16 model")
    # SageMaker env-driven paths
    p.add_argument("--train_dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--val_dir", default=os.environ.get("SM_CHANNEL_VAL", "/opt/ml/input/data/val"))
    p.add_argument("--model_dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    return p.parse_args()


def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    model_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if args.use_qlora:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # Attention and MLP projections. in_proj_qkv / in_proj_z / out_proj are the
        # linear-attention (Gated DeltaNet) layers of Qwen3.5; other models skip them.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "in_proj_qkv", "in_proj_z", "out_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    train_ds = load_dataset("json", data_files=os.path.join(args.train_dir, "train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=os.path.join(args.val_dir, "val.jsonl"), split="train")

    def to_prompt_completion(example):
        # Split into conversational prompt/completion so trl applies the chat
        # template and masks the prompt; loss is on the assistant tool call only.
        # Thinking off: the model answers with the tool call directly (Qwen3.5's
        # template thinks by default; templates without the flag ignore it).
        return {"prompt": example["messages"][:-1], "completion": example["messages"][-1:],
                "chat_template_kwargs": {"enable_thinking": False}}

    train_ds = train_ds.map(to_prompt_completion, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(to_prompt_completion, remove_columns=val_ds.column_names)

    sft_config = SFTConfig(
        output_dir=args.model_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_length=args.max_seq_len,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=True,
        report_to="none",
        packing=False,
        completion_only_loss=True,   # mask the prompt; train on the tool call
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train()

    # Save adapter
    trainer.save_model(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)

    # Optionally merge adapter into base for single-artifact deployment
    if args.merge_adapter:
        try:
            from peft import PeftModel
            merged_dir = os.path.join(args.model_dir, "merged")
            base = AutoModelForCausalLM.from_pretrained(
                args.model_id, torch_dtype=torch.bfloat16, device_map="auto")
            merged = PeftModel.from_pretrained(base, args.model_dir)
            merged = merged.merge_and_unload()
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)
            print(f"Saved merged model -> {merged_dir}")
        except Exception as e:  # noqa
            print(f"[warn] merge step skipped: {e}")


if __name__ == "__main__":
    main()
