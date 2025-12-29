import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_position_encoding(max_len: int, dim: int, device: torch.device):
    position = torch.arange(0, max_len, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def apply_film(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, strength: float = 0.1):
    """
    FiLM 调制，保持可微，强度可控。
    """
    return x * (1 + strength * gamma) + strength * beta


class WatermarkEncoder(nn.Module):
    """
    将可变长 payload 编码为连续调制参数 (gamma/beta)，用于对分解模型特征进行 FiLM 调制。
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 256,
        max_payload_bits: int = 64,
        len_token_bits: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_payload_bits = max_payload_bits
        self.len_token_bits = len_token_bits
        self.total_bits = len_token_bits + max_payload_bits
        self.hidden_dim = hidden_dim

        self.bit_embed = nn.Linear(1, hidden_dim)
        self.length_embed = nn.Embedding(max_payload_bits + 1, hidden_dim)

        self.encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.proj_after_gru = nn.Linear(hidden_dim * 2, hidden_dim)

        self.gamma_head = nn.Linear(hidden_dim, feature_dim)
        self.beta_head = nn.Linear(hidden_dim, feature_dim)

        self.register_buffer("positional_encoding", torch.zeros(self.total_bits, hidden_dim), persistent=False)

    def forward(self, bits: torch.Tensor, mask: torch.Tensor):
        """
        Args:
            bits: (B, total_bits) float in {0,1}
            mask: (B, total_bits) float mask, 1 for valid bits (len_token + payload), 0 for padding
        Returns:
            dict with gamma, beta, wm_code
        """
        B, L = bits.shape
        if L != self.total_bits:
            raise ValueError(f"bits length {L} != expected {self.total_bits}")

        device = bits.device
        if self.positional_encoding.shape[0] != self.total_bits or self.positional_encoding.device != device:
            # lazily materialize PE on device
            pe = _sinusoidal_position_encoding(self.total_bits, self.hidden_dim, device)
            self.positional_encoding = pe

        x = self.bit_embed(bits.unsqueeze(-1))  # (B, L, H)
        x = x + self.positional_encoding[:L]

        packed_out, _ = self.encoder(x)
        encoded = self.proj_after_gru(packed_out)  # (B, L, H)

        mask = mask.unsqueeze(-1)  # (B, L, 1)
        masked_encoded = encoded * mask
        denom = mask.sum(dim=1).clamp(min=1e-6)
        pooled = masked_encoded.sum(dim=1) / denom  # (B, H)

        payload_len = (mask.squeeze(-1).sum(dim=1) - self.len_token_bits).clamp(min=0, max=self.max_payload_bits).long()
        length_token = self.length_embed(payload_len)
        wm_code = pooled + length_token

        gamma = torch.tanh(self.gamma_head(wm_code))
        beta = torch.tanh(self.beta_head(wm_code))
        return {
            "gamma": gamma,
            "beta": beta,
            "wm_code": wm_code,
            "payload_len": payload_len,
        }
