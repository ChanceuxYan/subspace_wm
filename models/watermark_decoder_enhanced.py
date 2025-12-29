"""
增强版水印解码器 - 用于对抗VC攻击

主要改进：
1. 使用Transformer编码器处理o_matrix，增强特征提取能力
2. 添加特征对齐模块，将VC攻击后的特征对齐到原始空间
3. 使用更深的MLP和LayerNorm，提升模型容量
4. 添加交叉注意力机制，增强特征融合
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAlignment(nn.Module):
    """
    特征对齐模块：将VC攻击后的speaker embedding对齐到原始空间
    这有助于解码器从被改变的特征中恢复水印
    """
    def __init__(self, speaker_dim=256, hidden_dim=256, num_layers=2):
        super().__init__()
        layers = []
        for i in range(num_layers):
            if i == 0:
                layers.append(nn.Linear(speaker_dim, hidden_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            if i < num_layers - 1:
                layers.append(nn.Dropout(0.1))
        
        self.align_net = nn.Sequential(*layers)
        self.proj = nn.Linear(hidden_dim, speaker_dim)
    
    def forward(self, spk_emb_rec):
        """
        Args:
            spk_emb_rec: (B, speaker_dim) VC攻击后的speaker embedding
        Returns:
            aligned: (B, speaker_dim) 对齐后的speaker embedding
        """
        aligned = self.align_net(spk_emb_rec)
        aligned = self.proj(aligned)
        return aligned


class WatermarkDecoderEnhanced(nn.Module):
    """
    增强版水印解码器，使用Transformer和特征对齐机制
    用于从被VC攻击改变的特征中恢复水印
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
        use_feature_alignment: bool = True,
        use_transformer: bool = True,
        transformer_layers: int = 2,
    ):
        super().__init__()
        self.max_payload_bits = max_payload_bits
        self.len_token_bits = len_token_bits
        self.total_bits = len_token_bits + max_payload_bits
        self.num_heads = num_heads
        self.token_dim = token_dim
        self.use_feature_alignment = use_feature_alignment
        self.use_transformer = use_transformer

        # 特征对齐模块（可选）
        if use_feature_alignment:
            self.feature_alignment = FeatureAlignment(
                speaker_dim=speaker_dim,
                hidden_dim=hidden_dim,
                num_layers=2
            )
        else:
            self.feature_alignment = None

        # Transformer编码器处理o_matrix（可选）
        if use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=token_dim,  # 32
                nhead=4,  # token_dim必须能被nhead整除
                dim_feedforward=128,
                dropout=dropout,
                batch_first=True,
                activation='gelu',
            )
            self.o_matrix_encoder = nn.TransformerEncoder(
                encoder_layer, 
                num_layers=transformer_layers
            )
        else:
            self.o_matrix_encoder = None

        # 计算特征维度
        # attended features: (B, H, D) -> (B, H*D)
        attended_dim = num_heads * token_dim  # 8 * 32 = 256
        feature_dim = attended_dim + speaker_dim  # 256 + 256 = 512

        # 增强的MLP解码器
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, self.total_bits),
        )

    def forward(
        self, 
        o_matrix: torch.Tensor, 
        tokens: torch.Tensor, 
        spk_emb: torch.Tensor
    ):
        """
        Args:
            o_matrix: (B, H, N) 来自分解模型的注意力分数
            tokens:   (H, N, D) 基底字典
            spk_emb:  (B, speaker_dim) decoder 提取的说话人嵌入
        Returns:
            logits: (B, total_bits) 未经过 sigmoid 的输出
        """
        B = o_matrix.shape[0]
        
        # 1. 特征对齐（如果启用）
        if self.use_feature_alignment and self.feature_alignment is not None:
            spk_emb = self.feature_alignment(spk_emb)
        
        # 2. 聚合 tokens：O * K -> (B, H, D)
        attended = torch.einsum("bhn,hnd->bhd", o_matrix, tokens)  # (B, H, D)
        
        # 3. Transformer编码（如果启用）
        if self.use_transformer and self.o_matrix_encoder is not None:
            # attended: (B, H, D) -> Transformer需要序列维度
            # 将每个head作为一个序列元素
            attended = self.o_matrix_encoder(attended)  # (B, H, D)
        
        # 4. 展平特征
        flat_feat = attended.reshape(B, -1)  # (B, H*D)
        
        # 5. 拼接speaker embedding
        feat = torch.cat([flat_feat, spk_emb], dim=-1)  # (B, H*D + speaker_dim)
        
        # 6. MLP解码
        logits = self.mlp(feat)
        return logits


# 兼容性：提供一个简化的增强版本（只增强MLP，不使用Transformer）
class WatermarkDecoderSimpleEnhanced(nn.Module):
    """
    简化增强版：只增强MLP，不使用Transformer（计算更高效）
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
        use_feature_alignment: bool = True,
    ):
        super().__init__()
        self.max_payload_bits = max_payload_bits
        self.len_token_bits = len_token_bits
        self.total_bits = len_token_bits + max_payload_bits
        self.num_heads = num_heads
        self.token_dim = token_dim

        # 特征对齐模块
        if use_feature_alignment:
            self.feature_alignment = FeatureAlignment(
                speaker_dim=speaker_dim,
                hidden_dim=hidden_dim,
                num_layers=2
            )
        else:
            self.feature_alignment = None

        feature_dim = num_heads * token_dim + speaker_dim

        # 增强的MLP（更深、使用LayerNorm）
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, self.total_bits),
        )

    def forward(self, o_matrix: torch.Tensor, tokens: torch.Tensor, spk_emb: torch.Tensor):
        B = o_matrix.shape[0]
        
        # 特征对齐
        if self.use_feature_alignment and self.feature_alignment is not None:
            spk_emb = self.feature_alignment(spk_emb)
        
        # 聚合 tokens
        attended = torch.einsum("bhn,hnd->bhd", o_matrix, tokens)
        flat_feat = attended.reshape(B, -1)
        
        # 拼接特征
        feat = torch.cat([flat_feat, spk_emb], dim=-1)
        
        # MLP解码
        logits = self.mlp(feat)
        return logits

