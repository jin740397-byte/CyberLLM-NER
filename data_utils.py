"""
data_utils.py
Data loading, tokenization, BIO-tagging, and batch collation for CyberLLM-NER.
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# ------------------------------------------------------------------
# Label vocabulary
# ------------------------------------------------------------------

ENTITY_TYPES = ["MAL", "VUL", "ATT", "TA", "SW", "IOC"]

BIO_LABELS = ["O"] + [f"B-{t}" for t in ENTITY_TYPES] + [f"I-{t}" for t in ENTITY_TYPES]
LABEL2ID = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}
NUM_LABELS = len(BIO_LABELS)


# ------------------------------------------------------------------
# CoNLL reader
# ------------------------------------------------------------------

def read_conll(filepath: str) -> List[Tuple[List[str], List[str]]]:
    """
    Read a CoNLL-format file (token TAB label per line, blank lines between sentences).

    Returns:
        List of (tokens, labels) tuples.
    """
    sentences = []
    tokens, labels = [], []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "":
                if tokens:
                    sentences.append((tokens, labels))
                    tokens, labels = [], []
            else:
                parts = line.split("\t")
                if len(parts) >= 2:
                    tokens.append(parts[0])
                    labels.append(parts[-1])
                elif len(parts) == 1:
                    tokens.append(parts[0])
                    labels.append("O")
        if tokens:
            sentences.append((tokens, labels))
    return sentences


# ------------------------------------------------------------------
# Tokenization with label alignment
# ------------------------------------------------------------------

def tokenize_and_align(
    tokens: List[str],
    labels: List[str],
    tokenizer,
    max_length: int = 256,
) -> Dict:
    """
    Tokenize word-piece tokens and align BIO labels to subword tokens.
    Labels are aligned so that only the first subword of each word keeps
    its label; subsequent subwords receive -100 (ignored in loss).
    """
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )

    word_ids = encoding.word_ids(batch_index=0)
    aligned_labels = []
    prev_word_id = None
    for word_id in word_ids:
        if word_id is None:
            aligned_labels.append(-100)
        elif word_id != prev_word_id:
            aligned_labels.append(LABEL2ID.get(labels[word_id], 0))
        else:
            aligned_labels.append(-100)
        prev_word_id = word_id

    encoding["labels"] = torch.tensor([aligned_labels], dtype=torch.long)
    return encoding


# ------------------------------------------------------------------
# PyTorch Dataset
# ------------------------------------------------------------------

class NERDataset(Dataset):
    """
    Dataset for cybersecurity NER.

    Args:
        filepath: Path to a CoNLL-format file.
        tokenizer: HuggingFace tokenizer (for BiLSTM word lookup and LLM tokenizer).
        llm_tokenizer: Tokenizer for the LLM encoder.
        max_length: Maximum sequence length in subword tokens.
        kg_vocab: Optional mapping from token string to KG entity index for retrieval.
    """

    def __init__(
        self,
        filepath: str,
        tokenizer,
        llm_tokenizer,
        max_length: int = 256,
        kg_vocab: Optional[Dict[str, int]] = None,
    ):
        self.sentences = read_conll(filepath)
        self.tokenizer = tokenizer
        self.llm_tokenizer = llm_tokenizer
        self.max_length = max_length
        self.kg_vocab = kg_vocab or {}

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        tokens, labels = self.sentences[idx]

        # Encode for BiLSTM (standard BERT-style tokenizer)
        bert_enc = tokenize_and_align(
            tokens, labels, self.tokenizer, self.max_length
        )

        # Encode for LLM (LLaMA tokenizer; labels not needed here)
        llm_enc = self.llm_tokenizer(
            " ".join(tokens),
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": bert_enc["input_ids"].squeeze(0),
            "attention_mask": bert_enc["attention_mask"].squeeze(0),
            "labels": bert_enc["labels"].squeeze(0),
            "llm_input_ids": llm_enc["input_ids"].squeeze(0),
            "llm_attention_mask": llm_enc["attention_mask"].squeeze(0),
        }


# ------------------------------------------------------------------
# DataLoader factory
# ------------------------------------------------------------------

def build_dataloader(
    filepath: str,
    tokenizer,
    llm_tokenizer,
    batch_size: int = 32,
    shuffle: bool = True,
    max_length: int = 256,
    num_workers: int = 0,
) -> DataLoader:
    dataset = NERDataset(
        filepath=filepath,
        tokenizer=tokenizer,
        llm_tokenizer=llm_tokenizer,
        max_length=max_length,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
