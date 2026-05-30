"""
model.py
CyberLLM-NER model architecture.

Components:
  1. Domain-adapted LLM encoder (LLaMA-3-8B with LoRA, frozen backbone)
  2. BiLSTM sequence encoder
  3. LLM-linked multi-head cross-attention fusion module
  4. CRF decoder with entity disambiguation
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModel, AutoTokenizer

from data_utils import NUM_LABELS, ID2LABEL
from knowledge_graph import KGRetriever


# ------------------------------------------------------------------
# 1. Character-level CNN embedding
# ------------------------------------------------------------------

class CharCNN(nn.Module):
    """Character-level CNN producing fixed-size token representations."""

    def __init__(self, vocab_size: int = 128, char_embed_dim: int = 30,
                 out_channels: int = 50, kernel_size: int = 3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, char_embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_embed_dim, out_channels, kernel_size, padding=kernel_size // 2)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            char_ids: (B, L, C) — batch of sentences with per-token character indices
        Returns:
            (B, L, out_channels)
        """
        B, L, C = char_ids.shape
        x = self.embedding(char_ids.view(B * L, C))       # (B*L, C, char_embed_dim)
        x = x.permute(0, 2, 1)                            # (B*L, char_embed_dim, C)
        x = F.relu(self.conv(x))                          # (B*L, out_channels, C)
        x = x.max(dim=-1).values                          # (B*L, out_channels)
        return x.view(B, L, -1)                           # (B, L, out_channels)


# ------------------------------------------------------------------
# 2. LLM encoder (LLaMA-3 with LoRA)
# ------------------------------------------------------------------

class LLMEncoder(nn.Module):
    """
    Loads LLaMA-3-8B with LoRA adapters.
    The backbone is frozen; only LoRA parameters are trainable.
    Extracts hidden states from layer 24 (0-indexed).
    """

    LLM_HIDDEN_DIM = 4096
    EXTRACT_LAYER = 24

    def __init__(self, model_name_or_path: str, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05):
        super().__init__()
        from transformers import AutoModelForCausalLM
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            output_hidden_states=True,
            torch_dtype=torch.float16,
        )
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        self.model = get_peft_model(base_model, lora_config)
        # Freeze the base model parameters; LoRA adapters remain trainable
        for name, param in self.model.named_parameters():
            if "lora_" not in name:
                param.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            hidden: (B, L, 4096) — hidden states at layer 24
        """
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # hidden_states is a tuple of (n_layers+1) tensors, each (B, L, D)
        hidden = outputs.hidden_states[self.EXTRACT_LAYER]
        return hidden.to(torch.float32)


# ------------------------------------------------------------------
# 3. BiLSTM sequence encoder
# ------------------------------------------------------------------

class BiLSTMEncoder(nn.Module):
    """
    2-layer bidirectional LSTM.
    Input: concatenation of word embeddings (SecBERT) + character CNN embeddings.
    """

    def __init__(self, word_embed_dim: int = 768, char_out_dim: int = 50,
                 hidden_size: int = 256, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        input_dim = word_embed_dim + char_out_dim
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_size * 2  # 512

    def forward(self, word_embeds: torch.Tensor, char_embeds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            word_embeds: (B, L, word_embed_dim)
            char_embeds: (B, L, char_out_dim)
        Returns:
            (B, L, 512)
        """
        x = torch.cat([word_embeds, char_embeds], dim=-1)
        x = self.dropout(x)
        out, _ = self.lstm(x)
        return self.dropout(out)


# ------------------------------------------------------------------
# 4. Multi-head cross-attention fusion
# ------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Multi-head cross-attention where BiLSTM features (queries) attend to
    LLM+KG features (keys/values).
    """

    def __init__(self, query_dim: int = 512, kv_dim: int = 4096 + 128,
                 num_heads: int = 8, d_k: int = 64, dropout: float = 0.3):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_k
        d_model = num_heads * d_k

        self.W_q = nn.Linear(query_dim, d_model, bias=False)
        self.W_k = nn.Linear(kv_dim, d_model, bias=False)
        self.W_v = nn.Linear(kv_dim, d_model, bias=False)
        self.W_o = nn.Linear(d_model, query_dim, bias=False)

        self.layer_norm = nn.LayerNorm(query_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            query:     (B, L, query_dim)   — BiLSTM features
            key_value: (B, L, kv_dim)      — [LLM features ; KG features]
            mask:      (B, L) boolean mask (True = valid token)
        Returns:
            fused: (B, L, query_dim)
        """
        B, L, _ = query.shape
        H, Dk = self.num_heads, self.d_k

        Q = self.W_q(query).view(B, L, H, Dk).transpose(1, 2)     # (B, H, L, Dk)
        K = self.W_k(key_value).view(B, L, H, Dk).transpose(1, 2)
        V = self.W_v(key_value).view(B, L, H, Dk).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Dk)  # (B, H, L, L)
        if mask is not None:
            # mask shape (B, L) → (B, 1, 1, L)
            scores = scores.masked_fill(~mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)                                  # (B, H, L, Dk)
        out = out.transpose(1, 2).contiguous().view(B, L, H * Dk)   # (B, L, d_model)
        out = self.W_o(out)                                          # (B, L, query_dim)

        # Residual + LayerNorm
        fused = self.layer_norm(query + out)
        return fused


# ------------------------------------------------------------------
# 5. Linear-chain CRF
# ------------------------------------------------------------------

class CRF(nn.Module):
    """
    Linear-chain CRF for sequence labeling.
    """

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _viterbi_decode(self, emissions: torch.Tensor, mask: torch.Tensor):
        B, L, T = emissions.shape
        viterbi_scores = self.start_transitions + emissions[:, 0]
        backpointers = []
        for t in range(1, L):
            broadcast_scores = viterbi_scores.unsqueeze(2)  # (B, T, 1)
            broadcast_emissions = emissions[:, t].unsqueeze(1)  # (B, 1, T)
            score = broadcast_scores + self.transitions + broadcast_emissions  # (B, T, T)
            best_scores, best_tags = score.max(dim=1)
            backpointers.append(best_tags)
            viterbi_scores = torch.where(mask[:, t].unsqueeze(1), best_scores, viterbi_scores)
        viterbi_scores += self.end_transitions
        _, best_last_tag = viterbi_scores.max(dim=1)
        best_path = [best_last_tag]
        for bp in reversed(backpointers):
            best_last_tag = bp[torch.arange(B), best_last_tag]
            best_path.append(best_last_tag)
        best_path.reverse()
        return torch.stack(best_path, dim=1)

    def forward(self, emissions: torch.Tensor, tags: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood (for training)."""
        B, L, T = emissions.shape

        # Score of gold sequence
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0:1]).squeeze(1)
        for t in range(1, L):
            m = mask[:, t].float()
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            emit = emissions[:, t].gather(1, tags[:, t:t+1]).squeeze(1)
            score += m * (trans + emit)
        # Partition function (forward algorithm)
        forward_var = self.start_transitions + emissions[:, 0]
        for t in range(1, L):
            broadcast_forward = forward_var.unsqueeze(2)          # (B, T, 1)
            broadcast_emissions = emissions[:, t].unsqueeze(1)    # (B, 1, T)
            log_sum = broadcast_forward + self.transitions + broadcast_emissions
            new_forward = torch.logsumexp(log_sum, dim=1)
            forward_var = torch.where(mask[:, t].unsqueeze(1), new_forward, forward_var)
        forward_var += self.end_transitions
        partition = torch.logsumexp(forward_var, dim=1)
        nll = partition - score
        return nll.mean()

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor):
        return self._viterbi_decode(emissions, mask)


# ------------------------------------------------------------------
# 6. Entity disambiguation (post-processing)
# ------------------------------------------------------------------

class EntityDisambiguator:
    """
    Resolves overlapping or conflicting entity spans using a composite
    scoring function combining CRF marginal probabilities and KG type
    compatibility (simplified heuristic).
    """

    # Pairs that commonly conflict in cybersecurity texts
    AMBIGUOUS_PAIRS = {("SW", "MAL"), ("VUL", "SW"), ("TA", "SW")}

    @staticmethod
    def resolve(spans: list, emissions: torch.Tensor) -> list:
        """
        Args:
            spans: List of (start, end, entity_type, score) tuples.
            emissions: (L, num_tags) emission scores from the linear layer.
        Returns:
            Disambiguated list of (start, end, entity_type) spans.
        """
        # Sort by span score descending; greedily pick non-overlapping spans
        spans = sorted(spans, key=lambda x: x[3], reverse=True)
        selected = []
        occupied = set()
        for start, end, etype, score in spans:
            positions = set(range(start, end))
            if not positions & occupied:
                selected.append((start, end, etype))
                occupied |= positions
        return sorted(selected, key=lambda x: x[0])


# ------------------------------------------------------------------
# 7. Full CyberLLM-NER model
# ------------------------------------------------------------------

class CyberLLMNER(nn.Module):
    """
    Full CyberLLM-NER framework.

    Args:
        llm_path: Path or HuggingFace model ID for the (domain-adapted) LLaMA-3-8B.
        word_embed_dim: Dimension of word embeddings (SecBERT default: 768).
        bilstm_hidden: Hidden size per direction of BiLSTM.
        kg_embed_path: Path to the pre-trained TransE entity embedding .npy file.
        num_labels: Number of BIO tag classes.
        lora_r: LoRA rank.
        lora_alpha: LoRA scaling factor.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        llm_path: str,
        word_embed_dim: int = 768,
        bilstm_hidden: int = 256,
        kg_embed_path: Optional[str] = None,
        num_labels: int = NUM_LABELS,
        lora_r: int = 16,
        lora_alpha: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_labels = num_labels

        # Word embedding layer (initialized from SecBERT; fine-tuned during NER training)
        self.word_embedding = nn.Embedding(30522, word_embed_dim, padding_idx=0)

        # Character-level CNN
        self.char_cnn = CharCNN(vocab_size=128, char_embed_dim=30, out_channels=50)

        # BiLSTM encoder
        self.bilstm = BiLSTMEncoder(
            word_embed_dim=word_embed_dim,
            char_out_dim=50,
            hidden_size=bilstm_hidden,
            num_layers=2,
            dropout=dropout,
        )
        bilstm_out_dim = bilstm_hidden * 2  # 512

        # LLM encoder
        self.llm_encoder = LLMEncoder(llm_path, lora_r=lora_r, lora_alpha=lora_alpha)
        llm_out_dim = LLMEncoder.LLM_HIDDEN_DIM  # 4096

        # KG retriever
        kg_dim = 0
        self.kg_retriever = None
        if kg_embed_path is not None:
            self.kg_retriever = KGRetriever(
                embeddings_path=kg_embed_path,
                token_embed_dim=bilstm_out_dim,
                top_k=5,
            )
            kg_dim = self.kg_retriever.embed_dim  # 128

        # Cross-attention fusion
        self.fusion = CrossAttentionFusion(
            query_dim=bilstm_out_dim,
            kv_dim=llm_out_dim + kg_dim,
            num_heads=8,
            d_k=64,
            dropout=dropout,
        )

        # Emission layer + CRF
        self.emission_layer = nn.Linear(bilstm_out_dim, num_labels)
        self.crf = CRF(num_labels)

        # Knowledge alignment projection (for auxiliary loss)
        if kg_dim > 0:
            self.ka_proj = nn.Linear(bilstm_out_dim, kg_dim)

        self.dropout = nn.Dropout(dropout)

    def _build_kv(self, llm_hidden: torch.Tensor,
                  bilstm_out: torch.Tensor) -> torch.Tensor:
        """Concatenate LLM hidden states with (optional) KG features."""
        if self.kg_retriever is not None:
            kg_feat = self.kg_retriever.retrieve(bilstm_out)  # (B, L, 128)
            return torch.cat([llm_hidden, kg_feat], dim=-1)
        return llm_hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        llm_input_ids: torch.Tensor,
        llm_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        char_ids: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            input_ids: (B, L) — token IDs for word embedding lookup
            attention_mask: (B, L) — padding mask (1 = valid)
            llm_input_ids: (B, L) — token IDs for LLM
            llm_attention_mask: (B, L) — padding mask for LLM
            labels: (B, L) — BIO label indices; -100 for ignored positions
            char_ids: (B, L, C) — character index tensor; optional

        Returns:
            If labels provided: scalar loss
            Otherwise: list of predicted tag sequences (one per batch item)
        """
        B, L = input_ids.shape

        # --- Word embeddings ---
        word_embeds = self.word_embedding(input_ids)  # (B, L, 768)

        # --- Character CNN embeddings ---
        if char_ids is not None:
            char_embeds = self.char_cnn(char_ids)     # (B, L, 50)
        else:
            char_embeds = torch.zeros(B, L, 50, device=input_ids.device)

        # --- BiLSTM ---
        bilstm_out = self.bilstm(word_embeds, char_embeds)  # (B, L, 512)

        # --- LLM encoder ---
        # Align LLM sequence length to BiLSTM sequence length via truncation/padding
        llm_hidden = self.llm_encoder(llm_input_ids, llm_attention_mask)  # (B, L_llm, 4096)
        if llm_hidden.shape[1] > L:
            llm_hidden = llm_hidden[:, :L, :]
        elif llm_hidden.shape[1] < L:
            pad = torch.zeros(B, L - llm_hidden.shape[1], llm_hidden.shape[2],
                              device=llm_hidden.device)
            llm_hidden = torch.cat([llm_hidden, pad], dim=1)

        # --- Build key/value tensor: [LLM ; KG] ---
        kv = self._build_kv(llm_hidden, bilstm_out)  # (B, L, 4096+128)

        # --- Cross-attention fusion ---
        mask_bool = attention_mask.bool()
        fused = self.fusion(bilstm_out, kv, mask=mask_bool)  # (B, L, 512)
        fused = self.dropout(fused)

        # --- Emission scores ---
        emissions = self.emission_layer(fused)  # (B, L, num_labels)

        if labels is not None:
            # Replace -100 with 0 for CRF (we mask those positions)
            valid_mask = (labels != -100)
            clamped_labels = labels.clone()
            clamped_labels[~valid_mask] = 0

            crf_loss = self.crf(emissions, clamped_labels, mask=valid_mask)

            # --- Knowledge alignment auxiliary loss ---
            ka_loss = torch.tensor(0.0, device=emissions.device)
            if self.kg_retriever is not None and hasattr(self, "ka_proj"):
                kg_feat = self.kg_retriever.retrieve(bilstm_out)  # (B, L, 128)
                fused_proj = self.ka_proj(fused)                   # (B, L, 128)
                # Contrastive alignment: minimize cosine distance for entity tokens
                entity_mask = (clamped_labels != 0) & valid_mask
                if entity_mask.any():
                    ka_loss = 1.0 - F.cosine_similarity(
                        fused_proj[entity_mask], kg_feat[entity_mask], dim=-1
                    ).mean()

            loss = crf_loss + 0.1 * ka_loss
            return loss

        # Decode with Viterbi
        valid_mask = attention_mask.bool()
        best_paths = self.crf.decode(emissions, mask=valid_mask)  # (B, L)
        predictions = []
        for i, path in enumerate(best_paths):
            seq_len = attention_mask[i].sum().item()
            predictions.append([ID2LABEL[t.item()] for t in path[:seq_len]])
        return predictions
