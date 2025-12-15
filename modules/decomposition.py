import torch
import torch.nn as nn
import torch.nn.functional as F

class MatrixDecomposition(nn.Module):
    def __init__(self, input_dim=256, num_heads=8, num_tokens=1000, token_dim=32):
        """
        统一基底分解模型
        Args:
            input_dim: FACodec speaker embedding 维度 (默认256)
            num_heads: 注意力头数 (H)
            num_tokens: 基底 Token 数量 (N)
            token_dim: 每个 Token 的维度 (D_k)
        """
        super().__init__()
        self.num_heads = num_heads
        self.token_dim = token_dim
        self.input_dim = input_dim

        # 1. Query Projection: 把 FACodec 的音色向量映射为 Query
        # Input: (B, 256) -> Output: (B, H * D_k)
        # 注意：通常 H * D_k = input_dim，这里 8 * 32 = 256
        self.query_proj = nn.Linear(input_dim, num_heads * token_dim)
        
        # 2. Unified Basis (Tokens K): 全局共享的字典
        # Shape: (Num_Heads, Num_Tokens, Token_Dim)
        self.tokens = nn.Parameter(torch.randn(num_heads, num_tokens, token_dim))
        
        # 初始化参数
        nn.init.xavier_uniform_(self.tokens)
        
    def get_score_matrix(self, spk_emb):
        """
        计算分数矩阵 O (用于嵌入水印)
        Args:
            spk_emb: (B, input_dim)
        Returns:
            o_matrix: (B, H, N) 注意力权重矩阵
        """
        B = spk_emb.shape[0]
        
        # (B, D) -> (B, H, D_k)
        q = self.query_proj(spk_emb).view(B, self.num_heads, self.token_dim)
        
        # K_T: (H, D_k, N)
        k_t = self.tokens.transpose(-1, -2)
        
        # Attention Score: Q * K^T
        # Einstein Summation: batch, head, dim, n_token -> batch, head, n_token
        logits = torch.einsum('bhd,hdn->bhn', q, k_t)
        
        # Scale & Softmax
        o_matrix = F.softmax(logits / (self.token_dim ** 0.5), dim=-1)
        return o_matrix

    def forward(self, spk_emb):
        """
        前向传播
        Returns:
            recon_vec: 重构的 speaker embedding (B, input_dim)
            o_matrix: 分数矩阵 (B, H, N)
        """
        # 1. 得到分数矩阵 O
        o_matrix = self.get_score_matrix(spk_emb) # (B, H, N)
        
        # 2. 重构 S = O * K
        # Einsum: (B, H, N) * (H, N, D_k) -> (B, H, D_k)
        recon = torch.einsum('bhn,hnd->bhd', o_matrix, self.tokens)
        
        # Flatten back to vector: (B, H*D_k)
        recon_vec = recon.reshape(spk_emb.shape[0], -1)
        
        return recon_vec, o_matrix