"""
增强版损失函数 - 用于对抗VC攻击的训练

主要新增损失：
1. 特征一致性损失：鼓励o_matrix在VC攻击后保持某些维度一致
2. 对抗损失：区分原始特征和VC攻击后的特征
3. 特征对齐损失：鼓励特征对齐模块学习更好的映射
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureConsistencyLoss(nn.Module):
    """
    特征一致性损失：即使VC攻击改变了说话人，水印信息应该保持一致
    
    通过鼓励o_matrix_rec和o_matrix在某些维度上保持一致来实现
    """
    def __init__(self, consistency_dim: int = 8, temperature: float = 0.1):
        """
        Args:
            consistency_dim: 要保持一致的维度数量（从num_heads中选择）
            temperature: 温度参数，用于softmax
        """
        super().__init__()
        self.consistency_dim = consistency_dim
        self.temperature = temperature
    
    def forward(self, o_matrix: torch.Tensor, o_matrix_rec: torch.Tensor):
        """
        Args:
            o_matrix: (B, H, N) 原始注意力权重矩阵
            o_matrix_rec: (B, H, N) VC攻击后的注意力权重矩阵
        Returns:
            loss: 特征一致性损失
        """
        B, H, N = o_matrix.shape
        
        # 选择前consistency_dim个头进行比较
        num_heads_to_compare = min(self.consistency_dim, H)
        o_matrix_selected = o_matrix[:, :num_heads_to_compare, :]  # (B, K, N)
        o_matrix_rec_selected = o_matrix_rec[:, :num_heads_to_compare, :]  # (B, K, N)
        
        # 计算每个头的KL散度（作为分布差异的度量）
        # 将o_matrix视为概率分布
        o_matrix_norm = F.softmax(o_matrix_selected / self.temperature, dim=-1)  # (B, K, N)
        o_matrix_rec_norm = F.softmax(o_matrix_rec_selected / self.temperature, dim=-1)  # (B, K, N)
        
        # KL散度：KL(P||Q) = sum(P * log(P/Q))
        kl_loss = F.kl_div(
            torch.log(o_matrix_rec_norm + 1e-10),
            o_matrix_norm,
            reduction='batchmean'
        )
        
        # 也可以使用余弦相似度作为辅助损失
        o_matrix_flat = o_matrix_selected.reshape(B, -1)  # (B, K*N)
        o_matrix_rec_flat = o_matrix_rec_selected.reshape(B, -1)  # (B, K*N)
        cosine_sim = F.cosine_similarity(o_matrix_flat, o_matrix_rec_flat, dim=1).mean()
        cosine_loss = 1.0 - cosine_sim
        
        # 组合损失
        total_loss = kl_loss + 0.5 * cosine_loss
        
        return total_loss


class AdversarialLoss(nn.Module):
    """
    对抗损失：训练一个判别器区分原始特征和VC攻击后的特征
    
    这个损失鼓励解码器能够从被攻击的特征中恢复水印
    """
    def __init__(self, feature_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        # 简单的判别器
        self.discriminator = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, spk_emb_orig: torch.Tensor, spk_emb_rec: torch.Tensor):
        """
        Args:
            spk_emb_orig: (B, feature_dim) 原始speaker embedding
            spk_emb_rec: (B, feature_dim) VC攻击后的speaker embedding
        Returns:
            loss: 对抗损失（鼓励判别器无法区分，即让攻击后的特征更像原始特征）
        """
        # 真实样本（原始特征）应该被判别为1
        real_pred = self.discriminator(spk_emb_orig)
        real_loss = F.binary_cross_entropy(real_pred, torch.ones_like(real_pred))
        
        # 攻击后的样本应该被判别为0（但我们希望它们被判别为1，即欺骗判别器）
        fake_pred = self.discriminator(spk_emb_rec.detach())  # detach避免梯度回传到判别器
        fake_loss = F.binary_cross_entropy(fake_pred, torch.zeros_like(fake_pred))
        
        # 判别器损失（用于训练判别器）
        disc_loss = real_loss + fake_loss
        
        # 生成器损失（用于训练解码器，鼓励攻击后的特征被判别为真实）
        gen_loss = F.binary_cross_entropy(
            self.discriminator(spk_emb_rec),
            torch.ones_like(fake_pred)
        )
        
        return {
            'discriminator_loss': disc_loss,
            'generator_loss': gen_loss,
        }


class FeatureAlignmentLoss(nn.Module):
    """
    特征对齐损失：鼓励特征对齐模块学习更好的映射
    
    通过最小化对齐后的特征与原始特征在某些不变维度上的差异
    """
    def __init__(self, alignment_weight: float = 0.1):
        super().__init__()
        self.alignment_weight = alignment_weight
    
    def forward(self, spk_emb_aligned: torch.Tensor, spk_emb_orig: torch.Tensor):
        """
        Args:
            spk_emb_aligned: (B, feature_dim) 对齐后的speaker embedding
            spk_emb_orig: (B, feature_dim) 原始speaker embedding
        Returns:
            loss: 对齐损失
        """
        # 使用余弦相似度损失
        spk_emb_aligned_norm = F.normalize(spk_emb_aligned, p=2, dim=1)
        spk_emb_orig_norm = F.normalize(spk_emb_orig, p=2, dim=1)
        cosine_sim = (spk_emb_aligned_norm * spk_emb_orig_norm).sum(dim=1).mean()
        alignment_loss = 1.0 - cosine_sim
        
        # 也可以使用L2损失
        l2_loss = F.mse_loss(spk_emb_aligned, spk_emb_orig)
        
        # 组合损失
        total_loss = self.alignment_weight * alignment_loss + (1 - self.alignment_weight) * l2_loss
        
        return total_loss


class RobustWatermarkLoss(nn.Module):
    """
    鲁棒水印损失：结合多种损失，提高对VC攻击的鲁棒性
    """
    def __init__(
        self,
        use_consistency_loss: bool = True,
        use_adversarial_loss: bool = False,
        use_alignment_loss: bool = False,
        lambda_consistency: float = 1.0,
        lambda_adversarial: float = 0.1,
        lambda_alignment: float = 0.1,
    ):
        super().__init__()
        self.use_consistency_loss = use_consistency_loss
        self.use_adversarial_loss = use_adversarial_loss
        self.use_alignment_loss = use_alignment_loss
        
        if use_consistency_loss:
            self.consistency_loss_fn = FeatureConsistencyLoss()
        if use_adversarial_loss:
            self.adversarial_loss_fn = AdversarialLoss()
        if use_alignment_loss:
            self.alignment_loss_fn = FeatureAlignmentLoss()
        
        self.lambda_consistency = lambda_consistency
        self.lambda_adversarial = lambda_adversarial
        self.lambda_alignment = lambda_alignment
    
    def forward(
        self,
        o_matrix: torch.Tensor = None,
        o_matrix_rec: torch.Tensor = None,
        spk_emb_orig: torch.Tensor = None,
        spk_emb_rec: torch.Tensor = None,
        spk_emb_aligned: torch.Tensor = None,
    ):
        """
        计算鲁棒水印损失
        
        Args:
            o_matrix: 原始注意力权重矩阵
            o_matrix_rec: VC攻击后的注意力权重矩阵
            spk_emb_orig: 原始speaker embedding
            spk_emb_rec: VC攻击后的speaker embedding
            spk_emb_aligned: 对齐后的speaker embedding
        Returns:
            dict: 包含各项损失的字典
        """
        losses = {}
        total_loss = 0.0
        
        if self.use_consistency_loss and o_matrix is not None and o_matrix_rec is not None:
            consistency_loss = self.consistency_loss_fn(o_matrix, o_matrix_rec)
            losses['consistency'] = consistency_loss
            total_loss += self.lambda_consistency * consistency_loss
        
        if self.use_adversarial_loss and spk_emb_orig is not None and spk_emb_rec is not None:
            adversarial_losses = self.adversarial_loss_fn(spk_emb_orig, spk_emb_rec)
            losses['adversarial_disc'] = adversarial_losses['discriminator_loss']
            losses['adversarial_gen'] = adversarial_losses['generator_loss']
            total_loss += self.lambda_adversarial * adversarial_losses['generator_loss']
        
        if self.use_alignment_loss and spk_emb_aligned is not None and spk_emb_orig is not None:
            alignment_loss = self.alignment_loss_fn(spk_emb_aligned, spk_emb_orig)
            losses['alignment'] = alignment_loss
            total_loss += self.lambda_alignment * alignment_loss
        
        losses['total'] = total_loss
        return losses

