import torch

class SVDWatermarker:
    def __init__(self, step_size=0.1, device='cuda'):
        """
        基于 Head 向量 L2 范数的 QIM 水印嵌入器
        (数学上等价于对每个 Head 独立进行 Rank-1 SVD 调制)
        """
        self.step_size = step_size
        self.device = device

    def embed(self, o_matrix, watermark_bits):
        """
        注入水印
        Args:
            o_matrix: (B, H, N)
            watermark_bits: (B, H) 0 or 1
        Returns:
            o_wm: 嵌入水印后的矩阵
            target_norms: 目标范数 (用于计算 Loss)
        """
        # 1. 计算每个 Head 的 L2 范数
        # norms: (B, H, 1)
        norms = torch.norm(o_matrix, p=2, dim=-1, keepdim=True)
        
        # 2. QIM 调制
        # q = floor(norm / step)
        q = torch.floor(norms / self.step_size)
        
        # 调整 q 的奇偶性以匹配 watermark_bits
        # watermark_bits: (B, H) -> (B, H, 1)
        target_bits = watermark_bits.unsqueeze(-1).long()
        current_bits = q.long() % 2
        
        # 如果当前量化区间的奇偶性不对，就移动到下一个区间
        mask = (current_bits != target_bits)
        q[mask] += 1
        
        # 计算目标范数 (量化到区间中心)
        target_norms = (q + 0.5) * self.step_size
        
        # 3. 缩放矩阵行向量
        # 原理: vec_new = vec_old * (target_norm / old_norm)
        # 加上 1e-8 防止除零
        scale_factor = target_norms / (norms + 1e-8)
        o_wm = o_matrix * scale_factor
        
        return o_wm, target_norms.squeeze(-1)

    def extract(self, o_matrix):
        """
        提取水印
        Args:
            o_matrix: (B, H, N)
        Returns:
            extracted_bits: (B, H)
            norms: (B, H)
        """
        # 1. 计算范数
        # norms: (B, H)
        norms = torch.norm(o_matrix, p=2, dim=-1)
        
        # 2. QIM 解调
        q = torch.floor(norms / self.step_size)
        extracted_bits = q.long() % 2
        
        return extracted_bits, norms