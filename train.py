"""
train.py
Training script for CyberLLM-NER.
"""

import argparse
import os
import random

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import AutoTokenizer

from data_utils import build_dataloader
from model import CyberLLMNER
from evaluate import evaluate


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: CyberLLMNER, lr_ner: float, lr_lora: float, weight_decay: float = 0.01):
    lora_params, ner_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(param)
        else:
            ner_params.append(param)
    return AdamW(
        [
            {"params": ner_params, "lr": lr_ner},
            {"params": lora_params, "lr": lr_lora},
        ],
        weight_decay=weight_decay,
    )


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Tokenizers
    bert_tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")  # SecBERT-style
    llm_tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token

    # Data loaders
    train_loader = build_dataloader(
        os.path.join(args.data_dir, "train.conll"),
        bert_tokenizer, llm_tokenizer,
        batch_size=args.batch_size, shuffle=True,
        max_length=args.max_length,
    )
    dev_loader = build_dataloader(
        os.path.join(args.data_dir, "dev.conll"),
        bert_tokenizer, llm_tokenizer,
        batch_size=args.batch_size, shuffle=False,
        max_length=args.max_length,
    )

    # Model
    model = CyberLLMNER(
        llm_path=args.llm_path,
        kg_embed_path=args.kg_embeddings,
        dropout=0.3,
    ).to(device)

    # Optimizer + scheduler
    optimizer = build_optimizer(model, lr_ner=args.lr, lr_lora=args.lora_lr)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=[args.lr, args.lora_lr],
        total_steps=total_steps,
        pct_start=warmup_steps / total_steps,
        anneal_strategy="cos",
    )

    best_f1 = 0.0
    patience_counter = 0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            llm_input_ids = batch["llm_input_ids"].to(device)
            llm_attention_mask = batch["llm_attention_mask"].to(device)

            loss = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                llm_input_ids=llm_input_ids,
                llm_attention_mask=llm_attention_mask,
                labels=labels,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        f1 = evaluate(model, dev_loader, device, return_f1=True)
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Dev F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
            print(f"  --> New best model saved (F1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience={args.patience})")
                break

    print(f"Training complete. Best dev F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CyberLLM-NER")
    parser.add_argument("--dataset", type=str, required=True, choices=["dnrti", "malwaretextdb", "cner"])
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with train/dev/test .conll files")
    parser.add_argument("--llm_path", type=str, required=True, help="Path or HuggingFace ID for LLaMA-3-8B")
    parser.add_argument("--kg_embeddings", type=str, default=None, help="Path to TransE embeddings .npy file")
    parser.add_argument("--output_dir", type=str, default="checkpoints/cyberllm-ner")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora_lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
