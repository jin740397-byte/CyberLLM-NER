"""
baseline_models.py
Baseline NER model implementations for comparison:
  1. BiLSTM-CRF          (standard deep learning baseline)
  2. BERTForNER           (BERT token classification)
  3. PromptNER            (LLM in-context learning, GPT-3.5 / GPT-4 style)
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from data_utils import NUM_LABELS, ID2LABEL, LABEL2ID


# ─────────────────────────────────────────────────────────────────────────────
# 1. BiLSTM-CRF baseline
# ─────────────────────────────────────────────────────────────────────────────

class BiLSTMCRFBaseline(nn.Module):
    """
    Standard BiLSTM-CRF NER model with GloVe/random word embeddings.
    Serves as the classic deep-learning baseline in the paper.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        embed_dim: int = 100,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_labels: int = NUM_LABELS,
        dropout: float = 0.5,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight = nn.Parameter(pretrained_embeddings)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size * 2, num_labels)

        # CRF parameters
        self.transitions = nn.Parameter(torch.empty(num_labels, num_labels))
        self.start_transitions = nn.Parameter(torch.empty(num_labels))
        self.end_transitions = nn.Parameter(torch.empty(num_labels))
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    # ── CRF helpers ─────────────────────────────────────────────────────────

    def _crf_forward(self, emissions, mask):
        B, L, T = emissions.shape
        log_alpha = self.start_transitions + emissions[:, 0]
        for t in range(1, L):
            emit = emissions[:, t].unsqueeze(1)             # (B, 1, T)
            trans = self.transitions.unsqueeze(0)           # (1, T, T)
            scores = log_alpha.unsqueeze(2) + trans + emit  # (B, T, T)
            new_alpha = torch.logsumexp(scores, dim=1)
            log_alpha = torch.where(mask[:, t].unsqueeze(1), new_alpha, log_alpha)
        log_alpha += self.end_transitions
        return torch.logsumexp(log_alpha, dim=1)

    def _crf_score(self, emissions, tags, mask):
        B, L, T = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, L):
            m = mask[:, t].float()
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            emit = emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score += m * (trans + emit)
        return score

    def _viterbi(self, emissions, mask):
        B, L, T = emissions.shape
        vscores = self.start_transitions + emissions[:, 0]
        backpointers = []
        for t in range(1, L):
            bcast = vscores.unsqueeze(2)
            emit = emissions[:, t].unsqueeze(1)
            scores = bcast + self.transitions + emit
            best_scores, best_tags = scores.max(dim=1)
            backpointers.append(best_tags)
            vscores = torch.where(mask[:, t].unsqueeze(1), best_scores, vscores)
        vscores += self.end_transitions
        _, last = vscores.max(dim=1)
        path = [last]
        for bp in reversed(backpointers):
            last = bp[torch.arange(B), last]
            path.append(last)
        path.reverse()
        return torch.stack(path, dim=1)

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        embeds = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(embeds)
        out = self.dropout(out)
        emissions = self.linear(out)

        mask = attention_mask.bool()
        if labels is not None:
            valid = labels != -100
            clamped = labels.clone()
            clamped[~valid] = 0
            score = self._crf_score(emissions, clamped, valid)
            partition = self._crf_forward(emissions, valid)
            return (partition - score).mean()

        paths = self._viterbi(emissions, mask)
        preds = []
        for i, path in enumerate(paths):
            seq_len = mask[i].sum().item()
            preds.append([ID2LABEL[t.item()] for t in path[:seq_len]])
        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 2. BERT-for-NER baseline
# ─────────────────────────────────────────────────────────────────────────────

class BERTForNER(nn.Module):
    """
    Standard BERT (or SecBERT) token-classification model.
    Fine-tuned end-to-end with a linear head + optional CRF.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = NUM_LABELS,
        dropout: float = 0.1,
        use_crf: bool = True,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        self.use_crf = use_crf
        if use_crf:
            self.transitions = nn.Parameter(torch.empty(num_labels, num_labels))
            self.start_transitions = nn.Parameter(torch.empty(num_labels))
            self.end_transitions = nn.Parameter(torch.empty(num_labels))
            nn.init.uniform_(self.transitions, -0.1, 0.1)
            nn.init.uniform_(self.start_transitions, -0.1, 0.1)
            nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _log_partition(self, emissions, mask):
        B, L, T = emissions.shape
        alpha = self.start_transitions + emissions[:, 0]
        for t in range(1, L):
            e = emissions[:, t].unsqueeze(1)
            s = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + e
            new_alpha = torch.logsumexp(s, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), new_alpha, alpha)
        alpha += self.end_transitions
        return torch.logsumexp(alpha, dim=1)

    def _gold_score(self, emissions, tags, mask):
        B, L, _ = emissions.shape
        s = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, L):
            m = mask[:, t].float()
            s += m * (self.transitions[tags[:, t - 1], tags[:, t]] +
                      emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1))
        return s

    def _viterbi(self, emissions, mask):
        B, L, T = emissions.shape
        v = self.start_transitions + emissions[:, 0]
        bps = []
        for t in range(1, L):
            scores = v.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            best, idx = scores.max(dim=1)
            bps.append(idx)
            v = torch.where(mask[:, t].unsqueeze(1), best, v)
        v += self.end_transitions
        _, last = (v).max(dim=1)
        path = [last]
        for bp in reversed(bps):
            last = bp[torch.arange(B), last]
            path.append(last)
        path.reverse()
        return torch.stack(path, dim=1)

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(out.last_hidden_state)
        emissions = self.classifier(seq)
        mask = attention_mask.bool()

        if labels is not None:
            if self.use_crf:
                valid = labels != -100
                clamped = labels.clone()
                clamped[~valid] = 0
                gs = self._gold_score(emissions, clamped, valid)
                lp = self._log_partition(emissions, valid)
                return (lp - gs).mean()
            else:
                loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
                return loss_fn(emissions.view(-1, emissions.shape[-1]), labels.view(-1))

        if self.use_crf:
            paths = self._viterbi(emissions, mask)
            preds = []
            for i, path in enumerate(paths):
                seq_len = mask[i].sum().item()
                preds.append([ID2LABEL[t.item()] for t in path[:seq_len]])
            return preds
        else:
            ids = emissions.argmax(dim=-1)
            preds = []
            for i, row in enumerate(ids):
                seq_len = mask[i].sum().item()
                preds.append([ID2LABEL[t.item()] for t in row[:seq_len]])
            return preds


# ─────────────────────────────────────────────────────────────────────────────
# 3. PromptNER (LLM in-context learning baseline)
# ─────────────────────────────────────────────────────────────────────────────

ENTITY_TYPES_PROMPT = {
    "MAL": "Malware (malware name, ransomware, trojan, backdoor, worm, botnet)",
    "VUL": "Vulnerability (CVE identifier, security flaw, exploit)",
    "ATT": "AttackTechnique (attack method, tactic, TTPs)",
    "TA":  "ThreatActor (APT group, nation-state actor, hacker group)",
    "SW":  "Software (software name, OS, application, hardware product)",
    "IOC": "IoC (IP address, domain, URL, file hash, registry key)",
}

FEW_SHOT_EXAMPLES = [
    {
        "text": "APT28 exploited CVE-2021-40444 in Microsoft Word to deliver Cobalt Strike.",
        "entities": [
            {"text": "APT28",         "label": "TA"},
            {"text": "CVE-2021-40444","label": "VUL"},
            {"text": "Microsoft Word","label": "SW"},
            {"text": "Cobalt Strike", "label": "MAL"},
        ],
    },
    {
        "text": "WannaCry spread via EternalBlue targeting Windows XP systems.",
        "entities": [
            {"text": "WannaCry",    "label": "MAL"},
            {"text": "EternalBlue", "label": "ATT"},
            {"text": "Windows XP",  "label": "SW"},
        ],
    },
]


class PromptNERBaseline:
    """
    Wraps an OpenAI-compatible API for few-shot NER through prompting.
    Set OPENAI_API_KEY environment variable before use.
    """

    SYSTEM_PROMPT = (
        "You are a cybersecurity named entity recognition system. "
        "Given a sentence, identify all named entities and classify them "
        "into one of the following types:\n"
        + "\n".join(f"- {k}: {v}" for k, v in ENTITY_TYPES_PROMPT.items())
        + "\nReturn your answer as a JSON array of objects with 'text' and 'label' fields. "
        "Return only the JSON array, nothing else."
    )

    def __init__(self, model: str = "gpt-3.5-turbo", temperature: float = 0.0,
                 n_shots: int = 5):
        self.model = model
        self.temperature = temperature
        self.n_shots = min(n_shots, len(FEW_SHOT_EXAMPLES))

    def _build_messages(self, text: str) -> List[dict]:
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        for ex in FEW_SHOT_EXAMPLES[:self.n_shots]:
            messages.append({"role": "user", "content": ex["text"]})
            import json
            messages.append({"role": "assistant",
                             "content": json.dumps(ex["entities"], ensure_ascii=False)})
        messages.append({"role": "user", "content": text})
        return messages

    def predict(self, text: str) -> List[dict]:
        """
        Returns a list of {'text': ..., 'label': ...} dicts.
        Requires openai package: pip install openai
        """
        import json as _json
        try:
            import openai
            client = openai.OpenAI()
            response = client.chat.completions.create(
                model=self.model,
                messages=self._build_messages(text),
                temperature=self.temperature,
            )
            raw = response.choices[0].message.content.strip()
            return _json.loads(raw)
        except Exception as e:
            print(f"[PromptNERBaseline] API error: {e}")
            return []

    def predict_conll(self, tokens: List[str]) -> List[str]:
        """
        Run inference on a token list and return BIO label sequence.
        Entity spans are matched back to tokens by string search.
        """
        text = " ".join(tokens)
        entities = self.predict(text)
        labels = ["O"] * len(tokens)
        for ent in entities:
            etype = ent.get("label", "O")
            surface = ent.get("text", "").split()
            for i in range(len(tokens) - len(surface) + 1):
                if tokens[i:i + len(surface)] == surface:
                    labels[i] = f"B-{etype}"
                    for j in range(i + 1, i + len(surface)):
                        labels[j] = f"I-{etype}"
                    break
        return labels
