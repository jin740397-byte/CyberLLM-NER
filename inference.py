"""
inference.py
Single-sentence and batch inference for CyberLLM-NER.
Supports plain-text input and outputs structured entity spans.
"""

import argparse
import json
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import torch
from transformers import AutoTokenizer

from data_utils import LABEL2ID, ID2LABEL, BIO_LABELS
from model import CyberLLMNER


# ---------------------------------------------------------------------------
# Output data structure
# ---------------------------------------------------------------------------

@dataclass
class Entity:
    text: str
    label: str
    start: int        # token index (inclusive)
    end: int          # token index (exclusive)

    def to_dict(self) -> Dict:
        return {"text": self.text, "label": self.label,
                "start": self.start, "end": self.end}


@dataclass
class NERResult:
    tokens: List[str]
    labels: List[str]
    entities: List[Entity] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "tokens": self.tokens,
            "labels": self.labels,
            "entities": [e.to_dict() for e in self.entities],
        }

    def pretty(self) -> str:
        lines = []
        for tok, lbl in zip(self.tokens, self.labels):
            lines.append(f"{tok:30s}  {lbl}")
        lines.append("")
        lines.append("Entities:")
        for e in self.entities:
            lines.append(f"  [{e.label}]  '{e.text}'  (tokens {e.start}–{e.end-1})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Span extraction from BIO label sequence
# ---------------------------------------------------------------------------

def bio_to_spans(tokens: List[str], labels: List[str]) -> List[Entity]:
    entities = []
    i = 0
    while i < len(labels):
        if labels[i].startswith("B-"):
            etype = labels[i][2:]
            j = i + 1
            while j < len(labels) and labels[j] == f"I-{etype}":
                j += 1
            surface = " ".join(tokens[i:j])
            entities.append(Entity(text=surface, label=etype, start=i, end=j))
            i = j
        else:
            i += 1
    return entities


# ---------------------------------------------------------------------------
# Inferencer class
# ---------------------------------------------------------------------------

class CyberNERInferencer:
    """
    Wraps a trained CyberLLMNER model for convenient text-level inference.

    Args:
        checkpoint_path: Path to a saved model state dict (.pt).
        llm_path: Path or HuggingFace model ID for LLaMA-3-8B.
        kg_embed_path: Optional path to TransE entity embeddings.
        device: 'cuda', 'cpu', or None (auto-detect).
        max_length: Maximum token sequence length.
    """

    def __init__(
        self,
        checkpoint_path: str,
        llm_path: str,
        kg_embed_path: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 256,
    ):
        self.max_length = max_length
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Tokenizers
        self.bert_tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
        self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_path)
        if self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        # Model
        self.model = CyberLLMNER(
            llm_path=llm_path,
            kg_embed_path=kg_embed_path,
        ).to(self.device)
        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

    # ------------------------------------------------------------------

    def _encode(self, tokens: List[str]):
        """Tokenize a word-list and return model-ready tensors."""
        bert_enc = self.bert_tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        llm_enc = self.llm_tokenizer(
            " ".join(tokens),
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        word_ids = bert_enc.word_ids(batch_index=0)
        return bert_enc, llm_enc, word_ids

    def _align_labels(self, word_ids, predicted_subword_labels: List[str],
                      tokens: List[str]) -> List[str]:
        """Map subword-level BIO predictions back to word-level labels."""
        aligned = []
        prev_word = None
        pred_iter = iter(predicted_subword_labels)
        for wid in word_ids:
            lbl = next(pred_iter, "O")
            if wid is None:
                continue
            if wid != prev_word:
                aligned.append(lbl)
                prev_word = wid
        return aligned[:len(tokens)]

    # ------------------------------------------------------------------

    def predict(self, text: str) -> NERResult:
        """
        Run NER on a single text string.

        Args:
            text: Raw text (sentence or short paragraph).

        Returns:
            NERResult with tokens, BIO labels, and extracted entity spans.
        """
        tokens = text.strip().split()
        bert_enc, llm_enc, word_ids = self._encode(tokens)

        input_ids = bert_enc["input_ids"].to(self.device)
        attention_mask = bert_enc["attention_mask"].to(self.device)
        llm_input_ids = llm_enc["input_ids"].to(self.device)
        llm_attention_mask = llm_enc["attention_mask"].to(self.device)

        with torch.no_grad():
            preds = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                llm_input_ids=llm_input_ids,
                llm_attention_mask=llm_attention_mask,
            )

        subword_labels = preds[0]  # list of BIO strings, subword-level
        word_labels = self._align_labels(word_ids, subword_labels, tokens)
        entities = bio_to_spans(tokens, word_labels)
        return NERResult(tokens=tokens, labels=word_labels, entities=entities)

    def predict_batch(self, texts: List[str]) -> List[NERResult]:
        """Run NER on a list of text strings."""
        return [self.predict(t) for t in texts]

    def predict_file(self, input_path: str, output_path: str, fmt: str = "jsonl"):
        """
        Process a plain-text file (one sentence per line) and write results.

        Args:
            input_path: Input file with one sentence per line.
            output_path: Output file path.
            fmt: 'jsonl' (one JSON object per line) or 'conll'.
        """
        with open(input_path, encoding="utf-8") as fin, \
             open(output_path, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                result = self.predict(line)
                if fmt == "jsonl":
                    fout.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
                else:  # conll
                    for tok, lbl in zip(result.tokens, result.labels):
                        fout.write(f"{tok}\t{lbl}\n")
                    fout.write("\n")
        print(f"Predictions written to: {output_path}")


# ---------------------------------------------------------------------------
# Interactive demo helper
# ---------------------------------------------------------------------------

def run_interactive(inferencer: CyberNERInferencer):
    print("CyberLLM-NER interactive inference. Type 'quit' to exit.\n")
    while True:
        try:
            text = input("Input: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            continue
        result = inferencer.predict(text)
        print(result.pretty())
        print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CyberLLM-NER inference")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--llm_path", required=True)
    parser.add_argument("--kg_embeddings", default=None)
    parser.add_argument("--text", default=None, help="Single text to annotate")
    parser.add_argument("--input_file", default=None)
    parser.add_argument("--output_file", default="predictions.jsonl")
    parser.add_argument("--format", choices=["jsonl", "conll"], default="jsonl")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    inferencer = CyberNERInferencer(
        checkpoint_path=args.checkpoint,
        llm_path=args.llm_path,
        kg_embed_path=args.kg_embeddings,
        device=args.device,
    )

    if args.interactive:
        run_interactive(inferencer)
    elif args.text:
        result = inferencer.predict(args.text)
        print(result.pretty())
        print("\nJSON:")
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    elif args.input_file:
        inferencer.predict_file(args.input_file, args.output_file, fmt=args.format)
    else:
        parser.print_help()
