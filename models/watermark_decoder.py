import torch
import torch.nn as nn


class WatermarkDecoder(nn.Module):
    """
    从分解特征中提取水印比特序列，支持可变长度（通过 mask 控制有效位）。
    """

    def __init__(
        self,
        max_payload_bits: int = 64,
        len_token_bits: int = 8,
        token_dim: int = 32,
        num_heads: int = 8,
        speaker_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_payload_bits = max_payload_bits
        self.len_token_bits = len_token_bits
        self.total_bits = len_token_bits + max_payload_bits
        self.num_heads = num_heads
        self.token_dim = token_dim

        feature_dim = num_heads * token_dim + speaker_dim

        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.total_bits),
        )

    def forward(self, o_matrix: torch.Tensor, tokens: torch.Tensor, spk_emb: torch.Tensor):
        """
        Args:
            o_matrix: (B, H, N) 来自分解模型的注意力分数
            tokens:   (H, N, D) 基底字典
            spk_emb:  (B, speaker_dim) decoder 提取的说话人嵌入
        Returns:
            logits: (B, total_bits) 未经过 sigmoid 的输出
        """
        # 聚合 tokens：O * K -> (B, H, D)
        attended = torch.einsum("bhn,hnd->bhd", o_matrix, tokens)
        flat_feat = attended.reshape(attended.size(0), -1)  # (B, H*D)

        feat = torch.cat([flat_feat, spk_emb], dim=-1)
        logits = self.mlp(feat)
        return logits
