"""
domain_pretrain.py
Continued pre-training of LLaMA-3-8B on a cybersecurity corpus using LoRA.

This script performs causal language model pre-training on unlabelled
cybersecurity text (NVD descriptions, MITRE ATT&CK, threat intel reports)
to domain-adapt the base LLM before it is used as the encoder in CyberLLM-NER.

Usage
-----
python domain_pretrain.py \
    --model_name  meta-llama/Meta-Llama-3-8B \
    --data_dir    data/pretrain_corpus \
    --output_dir  checkpoints/llama3-8b-cyber \
    --epochs      3 \
    --batch_size  4 \
    --grad_accum  8 \
    --lr          2e-5 \
    --lora_r      16 \
    --lora_alpha  32
"""

import argparse
import math
import os
import random
from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PretrainCorpus(Dataset):
    """
    Reads plain-text files from a directory and returns fixed-length
    tokenized chunks suitable for causal LM pre-training.
    """

    def __init__(self, data_dir: str, tokenizer, max_length: int = 1024,
                 extensions: tuple = (".txt", ".md")):
        self.chunks: List[List[int]] = []
        self.max_length = max_length

        all_tokens = []
        for path in sorted(Path(data_dir).rglob("*")):
            if path.suffix not in extensions:
                continue
            with open(path, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            ids = tokenizer.encode(text, add_special_tokens=False)
            all_tokens.extend(ids)
            all_tokens.append(tokenizer.eos_token_id)

        # Chunk into max_length windows
        for i in range(0, len(all_tokens) - max_length, max_length):
            self.chunks.append(all_tokens[i: i + max_length])

        print(f"[PretrainCorpus] Total tokens: {len(all_tokens):,}  "
              f"Chunks: {len(self.chunks):,}")

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        ids = torch.tensor(self.chunks[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def collate_fn(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {"input_ids": input_ids, "labels": labels}


# ---------------------------------------------------------------------------
# LoRA setup
# ---------------------------------------------------------------------------

def build_lora_model(model_name: str, lora_r: int, lora_alpha: int,
                     lora_dropout: float = 0.05, dtype=torch.float16):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def pretrain(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = PretrainCorpus(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_lora_model(
        args.model_name, args.lora_r, args.lora_alpha
    )
    model.train()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01,
    )
    total_steps = len(loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * 0.05)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(model.device)
            labels = batch["labels"].to(model.device)

            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            epoch_loss += outputs.loss.item()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.log_interval == 0:
                    avg = epoch_loss / (step + 1)
                    ppl = math.exp(min(avg, 20))
                    print(f"Epoch {epoch}  Step {global_step:6d}  "
                          f"Loss: {avg:.4f}  PPL: {ppl:.2f}  "
                          f"LR: {scheduler.get_last_lr()[0]:.2e}")

        avg_loss = epoch_loss / len(loader)
        print(f"\n=== Epoch {epoch} complete | Avg Loss: {avg_loss:.4f} ===\n")

        # Save checkpoint
        save_path = os.path.join(args.output_dir, f"epoch_{epoch}")
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"Checkpoint saved: {save_path}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(args.output_dir, "best")
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            print(f"  → New best checkpoint: {best_path}")

    print(f"\nDomain pre-training complete. Best checkpoint: {args.output_dir}/best")


# ---------------------------------------------------------------------------
# Perplexity evaluation helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_perplexity(model, tokenizer, text_path: str,
                        max_length: int = 1024) -> float:
    """
    Compute perplexity of the model on a held-out text file.
    Lower perplexity indicates better domain adaptation.
    """
    model.eval()
    with open(text_path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    ids = tokenizer.encode(text, return_tensors="pt",
                           add_special_tokens=False)[0]

    nlls = []
    for i in range(0, len(ids) - max_length, max_length):
        chunk = ids[i: i + max_length].unsqueeze(0).to(model.device)
        loss = model(input_ids=chunk, labels=chunk).loss
        nlls.append(loss.item())

    ppl = math.exp(sum(nlls) / len(nlls)) if nlls else float("inf")
    return ppl


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Domain pre-train LLaMA-3 on cybersecurity corpus")
    parser.add_argument("--model_name",  default="meta-llama/Meta-Llama-3-8B")
    parser.add_argument("--data_dir",    required=True, help="Directory with plain-text corpus files")
    parser.add_argument("--output_dir",  default="checkpoints/llama3-8b-cyber")
    parser.add_argument("--max_length",  type=int, default=1024)
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--grad_accum",  type=int, default=8,
                        help="Gradient accumulation steps (effective batch = batch_size × grad_accum)")
    parser.add_argument("--epochs",      type=int, default=3)
    parser.add_argument("--lr",          type=float, default=2e-5)
    parser.add_argument("--lora_r",      type=int, default=16)
    parser.add_argument("--lora_alpha",  type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_interval",type=int, default=50)
    parser.add_argument("--eval_file",   default=None,
                        help="Optional held-out file for perplexity evaluation after training")
    args = parser.parse_args()

    pretrain(args)

    if args.eval_file:
        from transformers import AutoModelForCausalLM as _AutoModel
        tok = AutoTokenizer.from_pretrained(os.path.join(args.output_dir, "best"))
        mdl = _AutoModel.from_pretrained(os.path.join(args.output_dir, "best"),
                                         torch_dtype=torch.float16, device_map="auto")
        ppl = evaluate_perplexity(mdl, tok, args.eval_file)
        print(f"\nHeld-out perplexity: {ppl:.2f}")
