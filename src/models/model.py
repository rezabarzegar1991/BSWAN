import math
import torch
import torch.nn as nn


class SimpleMLP(nn.Module):
    def __init__(self, input_dim=4500, hidden=512, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def predict_proba(model, x):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
    return probs


class PatchTransformer(nn.Module):
    """Transformer over fixed-size patches of the feature vector.

    Splits the 4500-dim vector into `num_patches` patches and applies a small
    Transformer encoder to learn cross-patch relationships (captures
    cross-asset and market interactions). This is a lightweight alternative
    to building explicit group-aware architectures.
    """

    def __init__(self, input_dim=4500, num_patches=50, dim=128, nhead=4, num_layers=2, num_classes=2):
        super().__init__()
        assert input_dim % num_patches == 0, "input_dim must be divisible by num_patches"
        self.input_dim = input_dim
        self.num_patches = num_patches
        self.patch_dim = input_dim // num_patches

        self.patch_proj = nn.Linear(self.patch_dim, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        # x: (batch, input_dim)
        b = x.size(0)
        patches = x.view(b, self.num_patches, self.patch_dim)  # (b, P, patch_dim)
        proj = self.patch_proj(patches)  # (b, P, dim)
        t_out = self.transformer(proj)  # (b, P, dim)
        t_out = t_out.permute(0, 2, 1)  # (b, dim, P)
        pooled = self.pool(t_out).squeeze(-1)  # (b, dim)
        return self.head(pooled)

class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * -(math.log(10000.0) / dim))
        pe = torch.zeros(1, max_len, dim)
        pe[0, :, 0::2] = torch.sin(pos * div_term)
        pe[0, :, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class BookSequenceTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 4500,
        num_patches: int = 50,
        dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        seq_len: int = 8,
        num_classes: int = 2,
    ):
        super().__init__()
        assert input_dim % num_patches == 0, "input_dim must be divisible by num_patches"
        self.num_patches = num_patches
        self.patch_dim = input_dim // num_patches
        self.seq_len = seq_len

        self.patch_proj = nn.Linear(self.patch_dim, dim)
        book_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 4,
            batch_first=True,
        )
        self.book_encoder = nn.TransformerEncoder(book_layer, num_layers=1)
        seq_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 4,
            batch_first=True,
        )
        self.sequence_encoder = nn.TransformerEncoder(seq_layer, num_layers=num_layers)
        self.pos_embedding = PositionalEncoding(dim, max_len=256)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, input_dim = x.shape
        assert seq_len == self.seq_len, "Input sequence length must match the configured seq_len"
        books = x.view(batch_size * seq_len, input_dim)
        patches = books.view(batch_size * seq_len, self.num_patches, self.patch_dim)
        proj = self.patch_proj(patches)
        encoded_books = self.book_encoder(proj)
        book_embeddings = encoded_books.mean(dim=1)
        book_embeddings = book_embeddings.view(batch_size, seq_len, -1)
        book_embeddings = self.pos_embedding(book_embeddings)
        sequence_out = self.sequence_encoder(book_embeddings)
        pooled = sequence_out.mean(dim=1)
        return self.head(pooled)
