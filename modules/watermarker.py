import torch

class SVDWatermarker:
    def __init__(self, step_size=0.1, device='cuda', min_norm_bound=0.04):
        """
        修正版水印嵌入器
        Args:
            min_norm_bound: 必须大于 sqrt(1/num_tokens)，对于 N=1000，建议 >= 0.04
        """
        self.step_size = step_size
        self.device = device
        self.min_norm_bound = min_norm_bound

    def embed(self, o_matrix, watermark_bits):
        # 1. 计算原始范数
        norms = torch.norm(o_matrix, p=2, dim=-1, keepdim=True)
        
        # 2. 偏移范数 (Offset) 以避开 Softmax 的物理下界
        # 我们对 (norms - min_bound) 进行量化
        norms_shifted = torch.relu(norms - self.min_norm_bound)
        
        # 3. QIM 量化
        q = torch.floor(norms_shifted / self.step_size)
        
        target_bits = watermark_bits.unsqueeze(-1).long()
        current_bits = q.long() % 2
        
        # 调整奇偶性
        mask = (current_bits != target_bits)
        q[mask] += 1
        
        # 4. 计算目标范数
        # 目标值 = 量化中心 + 下界偏移
        target_norms_shifted = (q + 0.5) * self.step_size
        target_norms = target_norms_shifted + self.min_norm_bound
        
        # 5. 缩放矩阵
        # 注意：这里虽然还是线性缩放，但因为目标值现在是物理可达的，
        # Decoder 更有可能通过调整 Embedding 的锐度来逼近这个目标。
        scale_factor = target_norms / (norms + 1e-8)
        o_wm = o_matrix * scale_factor
        
        return o_wm, target_norms.squeeze(-1)

    def extract(self, o_matrix):
        norms = torch.norm(o_matrix, p=2, dim=-1)
        
        # 同样需要减去偏移量再解调
        norms_shifted = torch.relu(norms - self.min_norm_bound)
        q = torch.floor(norms_shifted / self.step_size)
        extracted_bits = q.long() % 2
        
        return extracted_bits, norms