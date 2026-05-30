"""
evaluate.py
Evaluation script for CyberLLM-NER.
Computes token-level and span-level Precision, Recall, and F1-score.
"""

import argparse
import os
from typing import List

import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data_utils import build_dataloader, ID2LABEL
from model import CyberLLMNER


def decode_labels(label_ids: torch.Tensor) -> List[str]:
    """Convert a tensor of label indices (with -100) to a list of BIO strings."""
    return [ID2LABEL[idx.item()] for idx in label_ids if idx.item() != -100]


def evaluate(
    model: CyberLLMNER,
    dataloader: DataLoader,
    device: torch.device,
    return_f1: bool = False,
):
    """
    Evaluate the model on a DataLoader.

    Args:
        model: CyberLLMNER instance.
        dataloader: Validation or test DataLoader.
        device: Torch device.
        return_f1: If True, return only the macro F1 scalar (for early stopping).

    Returns:
        If return_f1: float F1 score.
        Otherwise: dict with 'precision', 'recall', 'f1', and 'report'.
    """
    model.eval()
    all_preds: List[List[str]] = []
    all_labels: List[List[str]] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            llm_input_ids = batch["llm_input_ids"].to(device)
            llm_attention_mask = batch["llm_attention_mask"].to(device)

            preds = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                llm_input_ids=llm_input_ids,
                llm_attention_mask=llm_attention_mask,
            )

            for i, pred in enumerate(preds):
                true = decode_labels(labels[i])
                all_preds.append(pred[: len(true)])
                all_labels.append(true)

    if return_f1:
        return f1_score(all_labels, all_preds)

    p = precision_score(all_labels, all_preds)
    r = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, digits=4)

    print(f"\nPrecision: {p:.4f}  Recall: {r:.4f}  F1: {f1:.4f}")
    print(report)

    return {"precision": p, "recall": r, "f1": f1, "report": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CyberLLM-NER")
    parser.add_argument("--dataset", type=str, required=True, choices=["dnrti", "malwaretextdb", "cner"])
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with test.conll")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--llm_path", type=str, required=True)
    parser.add_argument("--kg_embeddings", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bert_tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
    llm_tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token

    test_loader = build_dataloader(
        os.path.join(args.data_dir, "test.conll"),
        bert_tokenizer, llm_tokenizer,
        batch_size=args.batch_size, shuffle=False,
        max_length=args.max_length,
    )

    model = CyberLLMNER(
        llm_path=args.llm_path,
        kg_embed_path=args.kg_embeddings,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    evaluate(model, test_loader, device)
