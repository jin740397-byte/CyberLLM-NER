"""
augmentation.py
Data augmentation strategies for cybersecurity NER.

Techniques implemented
----------------------
1. EntitySwap   – replace entity mentions with synonyms from CyberKG or a gazetteer
2. LabelSmooth  – randomly set a fraction of O-tokens to I-<type> to teach the
                  model robustness to annotation noise
3. BackTranslation (stub) – placeholder for back-translation via HuggingFace
4. SynonymReplace – replace non-entity words with contextual synonyms
5. RandomDelete  – randomly delete non-entity tokens (document-level noise)
6. MixNER       – splice entity spans from one sentence into another
"""

import random
import re
from copy import deepcopy
from typing import List, Tuple, Dict, Optional

Sentence = Tuple[List[str], List[str]]   # (tokens, bio_labels)


# ---------------------------------------------------------------------------
# 1. EntitySwap
# ---------------------------------------------------------------------------

class EntitySwap:
    """
    Replace entity surface forms with equivalent strings drawn from a
    synonym dictionary.  In practice this dictionary is built from CyberKG
    aliases; here we provide a minimal built-in fallback.
    """

    _BUILT_IN: Dict[str, List[str]] = {
        "CVE": ["CVE-ALIAS", "the vulnerability"],
        "APT28": ["Fancy Bear", "Sofacy", "STRONTIUM"],
        "WannaCry": ["WanaCrypt0r", "WCry", "Wana Decryptor"],
        "Mimikatz": ["mimicat", "mimilib"],
    }

    def __init__(self, synonyms: Optional[Dict[str, List[str]]] = None, p: float = 0.3):
        self.synonyms = synonyms or self._BUILT_IN
        self.p = p  # probability of swapping any given entity span

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        out = []
        for tokens, labels in sentences:
            tokens, labels = list(tokens), list(labels)
            i = 0
            while i < len(tokens):
                if labels[i].startswith("B-") and random.random() < self.p:
                    span_end = i + 1
                    while span_end < len(tokens) and labels[span_end].startswith("I-"):
                        span_end += 1
                    surface = " ".join(tokens[i:span_end])
                    if surface in self.synonyms:
                        replacement = random.choice(self.synonyms[surface]).split()
                        etype = labels[i][2:]
                        new_labels = [f"B-{etype}"] + [f"I-{etype}"] * (len(replacement) - 1)
                        tokens[i:span_end] = replacement
                        labels[i:span_end] = new_labels
                        i += len(replacement)
                        continue
                i += 1
            out.append((tokens, labels))
        return out


# ---------------------------------------------------------------------------
# 2. LabelSmoothing (noise injection)
# ---------------------------------------------------------------------------

class LabelSmoothing:
    """
    Randomly flip a small fraction of O-tokens to a plausible entity label.
    This prevents the model from being over-confident on the O class.
    """

    ENTITY_TYPES = ["MAL", "VUL", "ATT", "TA", "SW", "IOC"]

    def __init__(self, noise_rate: float = 0.02):
        self.noise_rate = noise_rate

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        out = []
        for tokens, labels in sentences:
            labels = list(labels)
            for i, lbl in enumerate(labels):
                if lbl == "O" and random.random() < self.noise_rate:
                    etype = random.choice(self.ENTITY_TYPES)
                    labels[i] = f"B-{etype}"
            out.append((tokens, labels))
        return out


# ---------------------------------------------------------------------------
# 3. SynonymReplace (non-entity tokens)
# ---------------------------------------------------------------------------

_CYBER_SYNONYMS: Dict[str, List[str]] = {
    "attack":      ["intrusion", "breach", "exploit"],
    "exploit":     ["abuse", "leverage", "utilize"],
    "vulnerability": ["flaw", "weakness", "bug"],
    "network":     ["infrastructure", "system"],
    "malicious":   ["harmful", "dangerous", "hostile"],
    "detected":    ["identified", "observed", "found"],
    "deployed":    ["installed", "delivered", "executed"],
    "targeted":    ["aimed at", "focused on"],
}


class SynonymReplace:
    """Replace non-entity words with cyber-domain synonyms."""

    def __init__(self, p: float = 0.10, synonyms: Optional[Dict] = None):
        self.p = p
        self.synonyms = synonyms or _CYBER_SYNONYMS

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        out = []
        for tokens, labels in sentences:
            tokens = list(tokens)
            for i, (tok, lbl) in enumerate(zip(tokens, labels)):
                if lbl == "O" and tok.lower() in self.synonyms and random.random() < self.p:
                    tokens[i] = random.choice(self.synonyms[tok.lower()])
            out.append((tokens, labels))
        return out


# ---------------------------------------------------------------------------
# 4. RandomDelete
# ---------------------------------------------------------------------------

class RandomDelete:
    """Randomly delete non-entity tokens with probability p."""

    def __init__(self, p: float = 0.05):
        self.p = p

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        out = []
        for tokens, labels in sentences:
            new_tok, new_lbl = [], []
            for tok, lbl in zip(tokens, labels):
                if lbl == "O" and random.random() < self.p:
                    continue
                new_tok.append(tok)
                new_lbl.append(lbl)
            if new_tok:
                out.append((new_tok, new_lbl))
        return out


# ---------------------------------------------------------------------------
# 5. MixNER (entity splicing)
# ---------------------------------------------------------------------------

class MixNER:
    """
    Splice entity spans from a source sentence into a target sentence,
    creating a new synthetic example.  The target context is preserved;
    only one entity span is replaced per call.
    """

    def __init__(self, p: float = 0.15):
        self.p = p

    @staticmethod
    def _extract_spans(tokens, labels):
        """Return list of (start, end, etype, surface_tokens) for all entities."""
        spans = []
        i = 0
        while i < len(tokens):
            if labels[i].startswith("B-"):
                etype = labels[i][2:]
                j = i + 1
                while j < len(tokens) and labels[j].startswith("I-"):
                    j += 1
                spans.append((i, j, etype, tokens[i:j]))
                i = j
            else:
                i += 1
        return spans

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        if len(sentences) < 2:
            return sentences
        augmented = []
        for idx, (tokens, labels) in enumerate(sentences):
            if random.random() > self.p:
                augmented.append((tokens, labels))
                continue
            # Pick a donor sentence
            donor_idx = random.randint(0, len(sentences) - 1)
            while donor_idx == idx:
                donor_idx = random.randint(0, len(sentences) - 1)
            d_tokens, d_labels = sentences[donor_idx]
            donor_spans = self._extract_spans(d_tokens, d_labels)
            target_spans = self._extract_spans(tokens, labels)

            if not donor_spans or not target_spans:
                augmented.append((tokens, labels))
                continue

            # Choose compatible spans (same entity type)
            t_span = random.choice(target_spans)
            compatible = [s for s in donor_spans if s[2] == t_span[2]]
            if not compatible:
                augmented.append((tokens, labels))
                continue
            d_span = random.choice(compatible)

            # Splice
            t_start, t_end, etype, _ = t_span
            new_entity_tokens = d_span[3]
            new_labels = [f"B-{etype}"] + [f"I-{etype}"] * (len(new_entity_tokens) - 1)
            new_tokens = tokens[:t_start] + new_entity_tokens + tokens[t_end:]
            new_label_seq = labels[:t_start] + new_labels + labels[t_end:]
            augmented.append((new_tokens, new_label_seq))
        return augmented


# ---------------------------------------------------------------------------
# 6. AugmentationPipeline
# ---------------------------------------------------------------------------

class AugmentationPipeline:
    """
    Chain multiple augmentation strategies and apply them in sequence.

    Example
    -------
    pipeline = AugmentationPipeline([
        EntitySwap(p=0.3),
        SynonymReplace(p=0.1),
        RandomDelete(p=0.05),
        MixNER(p=0.15),
    ])
    augmented = pipeline(train_sentences)
    """

    def __init__(self, steps: list, repeat: int = 1):
        self.steps = steps
        self.repeat = repeat  # number of augmented copies per original sentence

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        all_augmented = list(sentences)
        for _ in range(self.repeat):
            batch = deepcopy(sentences)
            for step in self.steps:
                batch = step(batch)
            all_augmented.extend(batch)
        random.shuffle(all_augmented)
        return all_augmented


# ---------------------------------------------------------------------------
# Back-translation stub
# ---------------------------------------------------------------------------

class BackTranslation:
    """
    Placeholder for back-translation augmentation.
    Requires Helsinki-NLP translation models from HuggingFace.
    Translation path: EN → DE → EN (or EN → ZH → EN).

    Install: pip install transformers sentencepiece
    """

    def __init__(self, pivot_lang: str = "de", p: float = 0.1):
        self.pivot_lang = pivot_lang
        self.p = p
        self._en2pivot = None
        self._pivot2en = None

    def _load_models(self):
        from transformers import MarianMTModel, MarianTokenizer
        src = f"Helsinki-NLP/opus-mt-en-{self.pivot_lang}"
        tgt = f"Helsinki-NLP/opus-mt-{self.pivot_lang}-en"
        self._en2pivot = (MarianTokenizer.from_pretrained(src),
                          MarianMTModel.from_pretrained(src))
        self._pivot2en = (MarianTokenizer.from_pretrained(tgt),
                          MarianMTModel.from_pretrained(tgt))

    def _translate(self, text: str, tok, mdl) -> str:
        import torch
        inputs = tok([text], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            out = mdl.generate(**inputs)
        return tok.decode(out[0], skip_special_tokens=True)

    def __call__(self, sentences: List[Sentence]) -> List[Sentence]:
        if self._en2pivot is None:
            self._load_models()
        augmented = []
        for tokens, labels in sentences:
            if random.random() > self.p:
                augmented.append((tokens, labels))
                continue
            text = " ".join(tokens)
            try:
                pivot = self._translate(text, *self._en2pivot)
                back = self._translate(pivot, *self._pivot2en)
                new_tokens = back.split()
                # Labels cannot be directly transferred after free translation;
                # we keep original labels aligned to min(len) as a heuristic.
                min_len = min(len(new_tokens), len(labels))
                augmented.append((new_tokens[:min_len], labels[:min_len]))
            except Exception:
                augmented.append((tokens, labels))
        return augmented
