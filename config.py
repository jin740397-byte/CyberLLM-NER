"""
config.py
Centralised configuration dataclasses for CyberLLM-NER.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LLMConfig:
    """Configuration for the domain-adapted LLM encoder."""
    model_name_or_path: str = "meta-llama/Meta-Llama-3-8B"
    extract_layer: int = 24                   # which transformer layer to extract
    hidden_dim: int = 4096
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    torch_dtype: str = "float16"              # "float16" or "bfloat16"


@dataclass
class BiLSTMConfig:
    """Configuration for the BiLSTM sequence encoder."""
    word_embed_dim: int = 768                 # SecBERT embedding dimension
    char_embed_dim: int = 30
    char_cnn_out: int = 50
    char_vocab_size: int = 128
    char_kernel_size: int = 3
    hidden_size: int = 256                    # per direction
    num_layers: int = 2
    dropout: float = 0.3


@dataclass
class FusionConfig:
    """Configuration for the cross-attention fusion module."""
    num_heads: int = 8
    d_k: int = 64
    dropout: float = 0.3


@dataclass
class KGConfig:
    """Configuration for the CyberKG knowledge graph module."""
    embeddings_path: Optional[str] = None
    embed_dim: int = 128
    top_k: int = 5                            # entities to retrieve per token
    transe_margin: float = 1.0
    transe_epochs: int = 500
    transe_lr: float = 0.01
    transe_batch_size: int = 1024


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    dataset: str = "dnrti"                    # dnrti | malwaretextdb | cner
    data_dir: str = "data/dnrti"
    output_dir: str = "checkpoints/cyberllm-ner"
    max_length: int = 256
    batch_size: int = 32
    epochs: int = 30
    lr_ner: float = 3e-4                      # learning rate for NER components
    lr_lora: float = 2e-5                     # learning rate for LoRA adapters
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10                # fraction of total steps for warmup
    max_grad_norm: float = 1.0
    dropout: float = 0.3
    lambda_ka: float = 0.1                    # weight of knowledge-alignment loss
    patience: int = 5                         # early stopping patience
    seed: int = 42
    num_workers: int = 0
    fp16: bool = False                        # mixed-precision training


@dataclass
class EvalConfig:
    """Configuration for evaluation."""
    checkpoint: str = "checkpoints/cyberllm-ner/best_model.pt"
    batch_size: int = 32
    max_length: int = 256
    output_predictions: bool = False          # write predictions to file


@dataclass
class CyberLLMNERConfig:
    """Top-level config aggregating all sub-configs."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    bilstm: BiLSTMConfig = field(default_factory=BiLSTMConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    kg: KGConfig = field(default_factory=KGConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # Derived helpers (computed post-init)
    bilstm_out_dim: int = field(init=False)
    kv_dim: int = field(init=False)

    def __post_init__(self):
        self.bilstm_out_dim = self.bilstm.hidden_size * 2       # 512
        kg_dim = self.kg.embed_dim if self.kg.embeddings_path else 0
        self.kv_dim = self.llm.hidden_dim + kg_dim              # 4096 (+128)

    # ──────────────────────────────────────────────────────────────
    # Persistence helpers
    # ──────────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save config to a JSON file."""
        import json, dataclasses
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dataclasses.asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CyberLLMNERConfig":
        """Load config from a JSON file."""
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cfg = cls.__new__(cls)
        cfg.llm = LLMConfig(**data["llm"])
        cfg.bilstm = BiLSTMConfig(**data["bilstm"])
        cfg.fusion = FusionConfig(**data["fusion"])
        cfg.kg = KGConfig(**data["kg"])
        cfg.training = TrainingConfig(**data["training"])
        cfg.eval = EvalConfig(**data["eval"])
        cfg.__post_init__()
        return cfg
