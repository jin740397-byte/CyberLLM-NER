"""
preprocess.py
Raw-data preprocessing pipelines for DNRTI, MalwareTextDB, and CNER.

Each pipeline reads raw source files, tokenizes, assigns BIO labels,
and writes CoNLL-format output (token TAB label, blank line between sentences).

Usage examples
--------------
# NVD → CNER
python preprocess.py nvd --input_dir data/nvd_json --output_dir data/cner --split 0.7 0.15 0.15

# Convert already-annotated BRAT .ann files
python preprocess.py brat --input_dir data/dnrti_raw --output_dir data/dnrti
"""

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import List, Tuple, Dict, Optional

# ---------------------------------------------------------------------------
# BIO tagging helpers
# ---------------------------------------------------------------------------

LABEL_MAP = {
    "Malware":          "MAL",
    "Vulnerability":    "VUL",
    "AttackTechnique":  "ATT",
    "ThreatActor":      "TA",
    "Software":         "SW",
    "IoC":              "IOC",
    # MalwareTextDB labels
    "MalwareName":      "MAL",
    "AttackAction":     "ATT",
}


def spans_to_bio(tokens: List[str], spans: List[Tuple[int, int, str]]) -> List[str]:
    """
    Convert character-level span annotations to BIO token labels.

    Args:
        tokens: List of whitespace-tokenized words.
        spans:  List of (char_start, char_end, entity_type) tuples.

    Returns:
        List of BIO label strings, one per token.
    """
    labels = ["O"] * len(tokens)
    # Build char-offset → token index map
    char_to_tok = {}
    offset = 0
    for i, tok in enumerate(tokens):
        for j in range(len(tok)):
            char_to_tok[offset + j] = i
        offset += len(tok) + 1  # +1 for whitespace

    for start, end, etype in sorted(spans, key=lambda x: x[0]):
        short = LABEL_MAP.get(etype, etype[:3].upper())
        tok_start = char_to_tok.get(start)
        tok_end = char_to_tok.get(end - 1)
        if tok_start is None or tok_end is None:
            continue
        labels[tok_start] = f"B-{short}"
        for k in range(tok_start + 1, tok_end + 1):
            labels[k] = f"I-{short}"

    return labels


def write_conll(sentences: List[Tuple[List[str], List[str]]], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for tokens, labels in sentences:
            for tok, lbl in zip(tokens, labels):
                f.write(f"{tok}\t{lbl}\n")
            f.write("\n")


def split_sentences(sentences, ratios=(0.7, 0.15, 0.15), seed=42):
    random.seed(seed)
    random.shuffle(sentences)
    n = len(sentences)
    n_train = int(n * ratios[0])
    n_dev = int(n * ratios[1])
    return sentences[:n_train], sentences[n_train:n_train + n_dev], sentences[n_train + n_dev:]


# ---------------------------------------------------------------------------
# NVD JSON → CNER
# ---------------------------------------------------------------------------

CVE_PATTERN = re.compile(r"CVE-\d{4}-\d{4,7}")
SW_NAMES_FILE = os.path.join(os.path.dirname(__file__), "sw_names.txt")  # optional gazetteer


def load_sw_gazetteer() -> List[str]:
    if os.path.isfile(SW_NAMES_FILE):
        with open(SW_NAMES_FILE, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def extract_cner_from_nvd(nvd_json_path: str) -> List[Tuple[List[str], List[str]]]:
    """
    Parse a single NVD JSON feed file and produce (tokens, labels) pairs.
    Uses simple heuristics: CVE IDs → VUL, CVSS-mentioned products → SW.
    """
    sw_gazetteer = load_sw_gazetteer()

    with open(nvd_json_path, encoding="utf-8") as f:
        data = json.load(f)

    sentences = []
    items = data.get("CVE_Items", data.get("vulnerabilities", []))

    for item in items:
        # Navigate NVD 1.1 or 2.0 schema
        if "cve" in item:
            cve_obj = item["cve"]
            desc_list = (cve_obj.get("description", {}).get("description_data", []) or
                         cve_obj.get("descriptions", []))
            cve_id = (cve_obj.get("CVE_data_meta", {}).get("ID") or
                      cve_obj.get("id", ""))
        else:
            continue

        for desc in desc_list:
            text = desc.get("value", desc.get("value", ""))
            if not text or len(text) < 20:
                continue
            tokens = text.split()
            spans = []
            # CVE IDs
            for m in CVE_PATTERN.finditer(text):
                spans.append((m.start(), m.end(), "Vulnerability"))
            # Simple SW heuristic: known product names
            for sw in sw_gazetteer:
                for m in re.finditer(re.escape(sw), text, re.IGNORECASE):
                    spans.append((m.start(), m.end(), "Software"))

            labels = spans_to_bio(tokens, spans)
            sentences.append((tokens, labels))

    return sentences


def build_cner(input_dir: str, output_dir: str, ratios=(0.7, 0.15, 0.15)):
    all_sents = []
    for fname in Path(input_dir).glob("*.json"):
        all_sents.extend(extract_cner_from_nvd(str(fname)))
    print(f"Total sentences from NVD: {len(all_sents)}")
    train, dev, test = split_sentences(all_sents, ratios)
    write_conll(train, os.path.join(output_dir, "train.conll"))
    write_conll(dev,   os.path.join(output_dir, "dev.conll"))
    write_conll(test,  os.path.join(output_dir, "test.conll"))
    print(f"Written → {output_dir}  (train={len(train)}, dev={len(dev)}, test={len(test)})")


# ---------------------------------------------------------------------------
# BRAT .ann → CoNLL (for DNRTI / MalwareTextDB)
# ---------------------------------------------------------------------------

def parse_brat_ann(txt_path: str, ann_path: str) -> Tuple[List[str], List[str]]:
    """
    Read a BRAT .txt / .ann pair and return (tokens, bio_labels).
    """
    with open(txt_path, encoding="utf-8") as f:
        text = f.read()
    tokens = text.split()

    spans = []
    if os.path.isfile(ann_path):
        with open(ann_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if not parts or not parts[0].startswith("T"):
                    continue
                meta = parts[1].split()
                etype = meta[0]
                try:
                    start, end = int(meta[1]), int(meta[-1])
                except (ValueError, IndexError):
                    continue
                spans.append((start, end, etype))

    labels = spans_to_bio(tokens, spans)
    return tokens, labels


def build_from_brat(input_dir: str, output_dir: str, ratios=(0.7, 0.15, 0.15)):
    all_sents = []
    for txt_file in sorted(Path(input_dir).glob("*.txt")):
        ann_file = txt_file.with_suffix(".ann")
        tokens, labels = parse_brat_ann(str(txt_file), str(ann_file))
        if tokens:
            all_sents.append((tokens, labels))

    print(f"Loaded {len(all_sents)} documents from BRAT annotations.")
    train, dev, test = split_sentences(all_sents, ratios)
    write_conll(train, os.path.join(output_dir, "train.conll"))
    write_conll(dev,   os.path.join(output_dir, "dev.conll"))
    write_conll(test,  os.path.join(output_dir, "test.conll"))
    print(f"Written → {output_dir}  (train={len(train)}, dev={len(dev)}, test={len(test)})")


# ---------------------------------------------------------------------------
# Statistics helper
# ---------------------------------------------------------------------------

def print_stats(conll_path: str):
    from collections import Counter
    token_count = 0
    entity_counts: Counter = Counter()
    current_entity: Optional[str] = None

    with open(conll_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "":
                current_entity = None
                continue
            parts = line.split("\t")
            label = parts[-1] if len(parts) >= 2 else "O"
            token_count += 1
            if label.startswith("B-"):
                etype = label[2:]
                entity_counts[etype] += 1
                current_entity = etype

    print(f"\n=== {conll_path} ===")
    print(f"Tokens: {token_count}")
    print(f"Entities: {sum(entity_counts.values())}")
    for etype, cnt in sorted(entity_counts.items(), key=lambda x: -x[1]):
        print(f"  {etype:20s}: {cnt}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess datasets for CyberLLM-NER")
    sub = parser.add_subparsers(dest="command")

    p_nvd = sub.add_parser("nvd", help="Build CNER from NVD JSON feeds")
    p_nvd.add_argument("--input_dir", required=True)
    p_nvd.add_argument("--output_dir", required=True)
    p_nvd.add_argument("--split", nargs=3, type=float, default=[0.7, 0.15, 0.15])

    p_brat = sub.add_parser("brat", help="Convert BRAT annotations to CoNLL")
    p_brat.add_argument("--input_dir", required=True)
    p_brat.add_argument("--output_dir", required=True)
    p_brat.add_argument("--split", nargs=3, type=float, default=[0.7, 0.15, 0.15])

    p_stats = sub.add_parser("stats", help="Print dataset statistics")
    p_stats.add_argument("--file", required=True)

    args = parser.parse_args()

    if args.command == "nvd":
        build_cner(args.input_dir, args.output_dir, tuple(args.split))
    elif args.command == "brat":
        build_from_brat(args.input_dir, args.output_dir, tuple(args.split))
    elif args.command == "stats":
        print_stats(args.file)
    else:
        parser.print_help()
