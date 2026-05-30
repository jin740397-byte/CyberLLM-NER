# CyberLLM-NER: A Cybersecurity Named Entity Recognition Method Based on Large Language Model Linking

## Description

CyberLLM-NER is a novel framework for Named Entity Recognition (NER) in cybersecurity texts. It combines a domain-adapted LLaMA-3-8B large language model with a BiLSTM-CRF architecture via a multi-head cross-attention fusion mechanism. The framework also integrates a knowledge-enhanced feature injection module that leverages a cybersecurity knowledge graph (CyberKG), and an entity disambiguation component for handling ambiguous entity boundaries and type conflicts.

The method is evaluated on three benchmark datasets (DNRTI, MalwareTextDB, and CNER), achieving state-of-the-art F1-scores of 86.6%, 88.2%, and 84.4%, respectively.

---

## Dataset Information

### DNRTI (Detecting Named Entities in Reports of Threat Intelligence)
- **Description:** A benchmark dataset curated from publicly available cyber threat intelligence (CTI) reports, annotated with six entity types: Malware, Vulnerability, Attack Technique, Threat Actor, Software, and IoC.
- **Statistics:** 6,208 sentences, 14,523 entities
- **Source/Access:** The dataset follows the standard protocol from SemEval 2023 Task 8. Available via the associated shared task repository.
- **URL:** https://github.com/phandi/semeval-2023-ctie (SemEval 2023 Shared Task)
- **Split:** 70% train / 15% validation / 15% test (standard protocol)

### MalwareTextDB
- **Description:** A corpus of 39 Advanced Persistent Threat (APT) reports annotated with malware-related entities, including Malware, Vulnerability, and Attack Action types.
- **Statistics:** 4,763 sentences, 9,847 entities
- **Source/Access:** Originally published alongside the paper "MalwareTextDB: A Database for Annotated Malware Articles" (Lim et al., 2017). Available at:
- **URL:** https://github.com/FSecureLABS/MalwareTextDB
- **Split:** Standard train/dev/test split provided by the dataset authors.

### CNER (Cybersecurity Named Entity Recognition)
- **Description:** A dataset curated by the authors from National Vulnerability Database (NVD) descriptions and security advisories, annotated with the same six entity types as DNRTI.
- **Statistics:** 8,542 sentences, 19,216 entities
- **Source/Access:** NVD data sourced from the U.S. National Institute of Standards and Technology (NIST):
- **URL:** https://nvd.nist.gov/ (NVD JSON feeds used for corpus construction)
- **Accession:** NVD CVE data feeds (https://nvd.nist.gov/vuln/data-feeds), security advisories from vendor advisory portals.
- **Split:** 70% train / 15% validation / 15% test

---

## Code Information

| File | Description |
|------|-------------|
| `code/config.py` | Centralised hyperparameter dataclasses (LLM, BiLSTM, Fusion, KG, Training, Eval); JSON save/load |
| `code/model.py` | Core model architecture: Domain-adapted LLM encoder, BiLSTM encoder, cross-attention fusion, CRF decoder, entity disambiguation |
| `code/train.py` | Training script with AdamW optimizer, LoRA-aware learning rate scheduling, early stopping |
| `code/evaluate.py` | Evaluation script computing Precision, Recall, and F1-score using seqeval |
| `code/inference.py` | Inference interface: single sentence, batch, and file-level prediction; interactive demo; JSON/CoNLL output |
| `code/data_utils.py` | Data loading, tokenization, BIO label alignment, and DataLoader construction |
| `code/preprocess.py` | Raw-data preprocessing: NVD JSON → CNER CoNLL; BRAT annotation → CoNLL; dataset statistics |
| `code/knowledge_graph.py` | TransE training on CyberKG triples (offline); token-level knowledge feature retrieval (online) |
| `code/augmentation.py` | Data augmentation: EntitySwap, SynonymReplace, RandomDelete, MixNER, LabelSmoothing, BackTranslation, AugmentationPipeline |
| `code/baseline_models.py` | Baseline implementations: BiLSTM-CRF, BERT-for-NER (with optional CRF), PromptNER (OpenAI API few-shot) |
| `code/metrics.py` | Evaluation metrics: exact/partial span P/R/F1, per-type breakdown, confusion matrix, McNemar test, bootstrap CI |
| `code/visualization.py` | Result visualisation: confusion matrix, per-type F1 bar chart, ablation chart, data-efficiency curve, radar chart, attention heatmap, HTML entity highlighting |
| `code/domain_pretrain.py` | LLaMA-3-8B domain pre-training script with LoRA, gradient accumulation, cosine schedule, perplexity evaluation |
| `code/requirements.txt` | Python package dependencies |

---

## Usage Instructions

### 1. Clone and set up the environment

```bash
git clone https://github.com/<your-repo>/CyberLLM-NER.git
cd CyberLLM-NER
pip install -r code/requirements.txt
```

### 2. Prepare the data

Place the dataset files in the following structure:

```
data/
├── dnrti/
│   ├── train.conll
│   ├── dev.conll
│   └── test.conll
├── malwaretextdb/
│   ├── train.conll
│   ├── dev.conll
│   └── test.conll
└── cner/
    ├── train.conll
    ├── dev.conll
    └── test.conll
```

Each `.conll` file should use CoNLL-2003 format (token TAB label per line, blank lines between sentences).

### 3. Prepare the CyberKG embeddings

```bash
python code/knowledge_graph.py --kg_path data/cyberkg/triples.txt --output data/cyberkg/embeddings.npy
```

### 4. Domain-adapt the LLM

The domain-adapted LLaMA-3-8B checkpoint should be placed at `checkpoints/llama3-8b-cyber/`. Alternatively, use the HuggingFace model ID `meta-llama/Meta-Llama-3-8B` and run continued pre-training with LoRA using the provided script (see `code/train.py`).

### 5. Train CyberLLM-NER

```bash
python code/train.py \
    --dataset dnrti \
    --data_dir data/dnrti \
    --llm_path checkpoints/llama3-8b-cyber \
    --kg_embeddings data/cyberkg/embeddings.npy \
    --output_dir checkpoints/cyberllm-ner-dnrti \
    --batch_size 32 \
    --epochs 30 \
    --lr 3e-4 \
    --lora_lr 2e-5 \
    --seed 42
```

### 6. Evaluate

```bash
python code/evaluate.py \
    --dataset dnrti \
    --data_dir data/dnrti \
    --checkpoint checkpoints/cyberllm-ner-dnrti/best_model.pt \
    --llm_path checkpoints/llama3-8b-cyber \
    --kg_embeddings data/cyberkg/embeddings.npy
```

---

## Requirements

- Python >= 3.9
- PyTorch >= 2.1.0
- Transformers >= 4.36.0
- PEFT >= 0.7.0 (for LoRA)
- CUDA >= 11.8 (GPU recommended; minimum 12 GB VRAM for inference, 80 GB for training)

See `code/requirements.txt` for the full list.

---

## Methodology

The CyberLLM-NER framework consists of four main components:

1. **Domain-Adapted LLM Encoder:** LLaMA-3-8B is continually pre-trained on ~2.3 million cybersecurity sentences (NVD, MITRE ATT&CK, threat intelligence reports) using LoRA (rank=16, alpha=32). Features are extracted from the 24th layer.

2. **BiLSTM Sequence Encoder:** A 2-layer bidirectional LSTM (hidden size=256 per direction) with SecBERT word embeddings (dim=768) and character-level CNN embeddings (dim=50) as input.

3. **LLM-Linked Cross-Attention Fusion Module:** Multi-head cross-attention (8 heads) where BiLSTM features attend to LLM representations augmented with CyberKG entity embeddings (TransE, dim=128). Residual connection and layer normalization are applied.

4. **CRF Decoder with Entity Disambiguation:** A linear-chain CRF for globally optimal sequence labeling, followed by a post-processing disambiguation module that uses CRF marginal probabilities, knowledge graph type constraints, and cross-attention weights.

**Training:** AdamW optimizer, LR=3e-4 (NER components) and 2e-5 (LoRA adapters), cosine decay with 10% warmup, batch size=32, 30 epochs, early stopping (patience=5).

---

## Citations

If you use this code or the CNER dataset in your research, please cite:

```bibtex
@article{wang2024cyberllmner,
  title={CyberLLM-NER: A cybersecurity named entity recognition method based on large language model linking},
  author={Wang, Yixuan and Shen, Yuanzhuo},
  journal={PeerJ Computer Science},
  year={2024}
}
```

Please also cite the third-party datasets used:

```bibtex
@inproceedings{phandi2023semeval,
  title={SemEval-2023 Task 8: Causal Medical Claim Identification and Related PubMed Article Retrieval},
  author={Phandi, Peter and others},
  booktitle={Proceedings of the 17th International Workshop on Semantic Evaluation},
  year={2023}
}
```

---

## License

The code in this repository is released under the **MIT License**. See `LICENSE` for details.

The DNRTI and MalwareTextDB datasets are subject to their respective original licenses. The CNER dataset (curated by the authors) is released under **CC BY 4.0**.

---

## Contribution Guidelines

Contributions are welcome via pull requests. Please open an issue first to discuss proposed changes. Follow PEP 8 style guidelines and include unit tests for new functionality.
