"""
knowledge_graph.py
CyberKG knowledge graph: TransE embedding training (offline) and
token-level knowledge feature retrieval (online, used during NER).
"""

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ------------------------------------------------------------------
# Knowledge graph triple dataset
# ------------------------------------------------------------------

class TripleDataset(Dataset):
    """
    Simple dataset of (head, relation, tail) index triples for TransE training.

    File format: one triple per line, tab-separated entity/relation names.
    """

    def __init__(self, filepath: str):
        self.entity2id: Dict[str, int] = {}
        self.relation2id: Dict[str, int] = {}
        self.triples: List[Tuple[int, int, int]] = []

        with open(filepath, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) != 3:
                    continue
                h, r, t = parts
                if h not in self.entity2id:
                    self.entity2id[h] = len(self.entity2id)
                if r not in self.relation2id:
                    self.relation2id[r] = len(self.relation2id)
                if t not in self.entity2id:
                    self.entity2id[t] = len(self.entity2id)
                self.triples.append(
                    (self.entity2id[h], self.relation2id[r], self.entity2id[t])
                )

        self.n_entities = len(self.entity2id)
        self.n_relations = len(self.relation2id)

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        return torch.tensor(self.triples[idx], dtype=torch.long)


# ------------------------------------------------------------------
# TransE model
# ------------------------------------------------------------------

class TransE(nn.Module):
    """
    Translating embeddings (TransE) for knowledge graph representation learning.
    Scoring function: ||h + r - t||_2
    """

    def __init__(self, n_entities: int, n_relations: int, embed_dim: int = 128, margin: float = 1.0):
        super().__init__()
        self.entity_embeddings = nn.Embedding(n_entities, embed_dim)
        self.relation_embeddings = nn.Embedding(n_relations, embed_dim)
        self.margin = margin
        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.entity_embeddings.weight, -6 / (self.entity_embeddings.embedding_dim ** 0.5),
                         6 / (self.entity_embeddings.embedding_dim ** 0.5))
        nn.init.uniform_(self.relation_embeddings.weight, -6 / (self.relation_embeddings.embedding_dim ** 0.5),
                         6 / (self.relation_embeddings.embedding_dim ** 0.5))
        with torch.no_grad():
            F.normalize(self.relation_embeddings.weight, p=2, dim=1, out=self.relation_embeddings.weight)

    def forward(self, heads, relations, tails, neg_tails):
        h = F.normalize(self.entity_embeddings(heads), p=2, dim=1)
        r = self.relation_embeddings(relations)
        t = F.normalize(self.entity_embeddings(tails), p=2, dim=1)
        t_neg = F.normalize(self.entity_embeddings(neg_tails), p=2, dim=1)

        pos_score = torch.norm(h + r - t, p=2, dim=1)
        neg_score = torch.norm(h + r - t_neg, p=2, dim=1)

        loss = torch.mean(F.relu(self.margin + pos_score - neg_score))
        return loss

    def get_entity_embeddings(self) -> np.ndarray:
        with torch.no_grad():
            emb = F.normalize(self.entity_embeddings.weight, p=2, dim=1)
        return emb.cpu().numpy()


# ------------------------------------------------------------------
# Offline: train TransE and save embeddings
# ------------------------------------------------------------------

def train_transe(kg_path: str, output_path: str, embed_dim: int = 128, epochs: int = 500,
                 batch_size: int = 1024, lr: float = 0.01):
    dataset = TripleDataset(kg_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = TransE(dataset.n_entities, dataset.n_relations, embed_dim=embed_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print(f"Training TransE on {dataset.n_entities} entities, {dataset.n_relations} relations ...")
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            heads, relations, tails = batch[:, 0], batch[:, 1], batch[:, 2]
            # Corrupt tails for negative sampling
            neg_tails = torch.randint(0, dataset.n_entities, (len(tails),), device=device)
            loss = model(heads, relations, tails, neg_tails)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | Loss: {total_loss / len(loader):.4f}")

    embeddings = model.get_entity_embeddings()
    entity_vocab = {name: idx for name, idx in dataset.entity2id.items()}
    np.save(output_path, embeddings)
    # Save entity vocabulary alongside
    vocab_path = output_path.replace(".npy", "_vocab.npy")
    np.save(vocab_path, entity_vocab)
    print(f"Saved {embeddings.shape[0]} entity embeddings to {output_path}")


# ------------------------------------------------------------------
# Online: knowledge feature retrieval during NER inference
# ------------------------------------------------------------------

class KGRetriever:
    """
    Given a token string, retrieves the top-k most similar CyberKG entity
    embeddings and returns an attention-weighted aggregate vector.
    """

    def __init__(self, embeddings_path: str, token_embed_dim: int = 768, top_k: int = 5):
        self.embeddings = torch.tensor(np.load(embeddings_path), dtype=torch.float)  # (E, D_kg)
        self.top_k = top_k
        self.embed_dim = self.embeddings.shape[1]
        # Linear projection from token embedding space to KG embedding space for similarity
        self.proj = nn.Linear(token_embed_dim, self.embed_dim, bias=False)

    def to(self, device):
        self.embeddings = self.embeddings.to(device)
        self.proj = self.proj.to(device)
        return self

    def retrieve(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_embeddings: (B, L, token_embed_dim) — token representations from BiLSTM or BERT
        Returns:
            kg_features: (B, L, embed_dim) — knowledge-augmented features
        """
        B, L, D = token_embeddings.shape
        projected = self.proj(token_embeddings)  # (B, L, D_kg)
        projected_norm = F.normalize(projected, p=2, dim=-1)
        kg_norm = F.normalize(self.embeddings, p=2, dim=-1)  # (E, D_kg)

        # Cosine similarity: (B, L, E)
        sim = torch.matmul(projected_norm, kg_norm.T)
        # Top-k similarity weights
        topk_sim, topk_idx = sim.topk(self.top_k, dim=-1)  # (B, L, k)
        topk_weights = F.softmax(topk_sim, dim=-1).unsqueeze(-1)  # (B, L, k, 1)
        # Gather top-k embeddings: (B, L, k, D_kg)
        topk_emb = self.embeddings[topk_idx]  # (B, L, k, D_kg)
        # Weighted sum: (B, L, D_kg)
        kg_features = (topk_weights * topk_emb).sum(dim=2)
        return kg_features


# ------------------------------------------------------------------
# CLI entry point for offline TransE training
# ------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TransE on CyberKG triples")
    parser.add_argument("--kg_path", type=str, required=True, help="Path to triples TSV file")
    parser.add_argument("--output", type=str, default="embeddings.npy", help="Output .npy file")
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    train_transe(args.kg_path, args.output, args.embed_dim, args.epochs, args.batch_size, args.lr)
