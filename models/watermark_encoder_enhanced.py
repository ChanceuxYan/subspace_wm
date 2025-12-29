"""
增强版水印编码器 - 用于对抗VC攻击

主要改进：
1. 增加GRU层数和容量（可选）
2. 提供Transformer选项（可选）
3. 增强特征提取能力
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .watermark_encoder import _sinusoidal_position_encoding, apply_film


class WatermarkEncoderEnhanced(nn.Module):
    """
    增强版水印编码器，提供更强的编码能力
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 256,
        max_payload_bits: int = 64,
        len_token_bits: int = 8,
        num_layers: int = 3,  # 增加到3层
        dropout: float = 0.1,
        use_transformer: bool = False,  # 可选使用Transformer
        transformer_layers: int = 3,
    ):
        super().__init__()
        self.max_payload_bits = max_payload_bits
        self.len_token_bits = len_token_bits
        self.total_bits = len_token_bits + max_payload_bits
        self.hidden_dim = hidden_dim
        self.use_transformer = use_transformer

        self.bit_embed = nn.Linear(1, hidden_dim)
        self.length_embed = nn.Embedding(max_payload_bits + 1, hidden_dim)

        if use_transformer:
            # 使用Transformer编码器
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation='gelu',
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
            self.proj_after_encoder = nn.Linear(hidden_dim, hidden_dim)
        else:
            # 使用增强的GRU（更多层数）
            self.encoder = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=True,
            )
            self.proj_after_encoder = nn.Linear(hidden_dim * 2, hidden_dim)

        # 增强的输出头：使用更深的网络
        self.gamma_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, feature_dim),
        )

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
            pe = _sinusoidal_position_encoding(self.total_bits, self.hidden_dim, device)
            self.positional_encoding = pe

        x = self.bit_embed(bits.unsqueeze(-1))  # (B, L, H)
        x = x + self.positional_encoding[:L]

        if self.use_transformer:
            # Transformer编码
            encoded = self.encoder(x)  # (B, L, H)
            # 对序列维度进行masked pooling
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)
            masked_encoded = encoded * mask_expanded
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, 1)
            pooled = masked_encoded.sum(dim=1) / denom  # (B, H)
            encoded = self.proj_after_encoder(pooled)
        else:
            # GRU编码
            packed_out, _ = self.encoder(x)
            encoded = self.proj_after_encoder(packed_out)  # (B, L, H)
            # Masked pooling
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)
            masked_encoded = encoded * mask_expanded
            denom = mask.sum(dim=1).clamp(min=1e-6)
            pooled = masked_encoded.sum(dim=1) / denom  # (B, H)
            encoded = pooled

        payload_len = (mask.sum(dim=1) - self.len_token_bits).clamp(min=0, max=self.max_payload_bits).long()
        length_token = self.length_embed(payload_len)
        wm_code = encoded + length_token

        gamma = torch.tanh(self.gamma_head(wm_code))
        beta = torch.tanh(self.beta_head(wm_code))
        return {
            "gamma": gamma,
            "beta": beta,
            "wm_code": wm_code,
            "payload_len": payload_len,
        }

