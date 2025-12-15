import torch
import torch.nn.functional as F
import torch.nn as nn
from ns3_codec.melspec import MelSpectrogram

class ReconstructionLoss(nn.Module):
    """
    复合重构损失：L1 Time Domain + Mel Spectrogram Loss
    """
    def __init__(self, sample_rate=16000, n_fft=1024, num_mels=80, hop_size=200, win_size=800, fmin=0, fmax=8000):
        super().__init__()
        # 梅尔谱变换器
        self.mel_transform = MelSpectrogram(
            n_fft=n_fft, num_mels=num_mels, sampling_rate=sample_rate,
            hop_size=hop_size, win_size=win_size, fmin=fmin, fmax=fmax
        )

    def forward(self, pred_wav, target_wav):
        # 1. 时域损失 (L1) - 保证波形大体一致
        loss_time = F.l1_loss(pred_wav, target_wav)
        
        # 2. 频域损失 (Mel Loss) - 保证听感和音色 [关键!]
        # pred_wav: (B, 1, T) -> squeeze -> (B, T)
        pred_mel = self.mel_transform(pred_wav.squeeze(1))
        target_mel = self.mel_transform(target_wav.squeeze(1))
        
        # L1 Mel Loss
        loss_mel = F.l1_loss(pred_mel, target_mel)
        
        # 组合：通常 Mel Loss 的数值量级较大，不需要太大权重
        # 这里的 45.0 是一个经验值，平衡 Time 和 Mel 的量级
        total_loss = loss_time + loss_mel 
        
        return total_loss

def watermark_loss(pred_sigmas, target_sigmas):
    """
    水印一致性损失
    pred_sigmas: 从生成音频中提取出的最大奇异值 (B, H)
    target_sigmas: 嵌入时的目标奇异值 (B, H)
    """
    return F.mse_loss(pred_sigmas, target_sigmas)

def robust_watermark_loss(pred_norms, target_norms, step_size=1.0, margin=0.25):
    """
    鲁棒水印损失：结合 MSE 和 边界惩罚 (Margin Loss)
    """
    # 1. 基础 MSE
    mse_loss = F.mse_loss(pred_norms, target_norms)
    
    # 2. 边界惩罚
    normalized = pred_norms / step_size
    dist_to_boundary = torch.abs(normalized - torch.round(normalized))
    margin_loss = torch.relu(margin - dist_to_boundary).mean()
    
    return mse_loss + margin_loss

def reconstruction_loss(pred_wav, target_wav, sample_rate=16000):
    """
    简单的时域+频域重构损失
    """
    # 1. 时域 L1
    loss_time = F.l1_loss(pred_wav, target_wav)
    
    # 2. 频域 (Mel Spectrogram)
    # 为了简化依赖，这里只写 L1，实际建议使用 Multi-Scale STFT Loss
    # 如果你有 ns3_codec 的 melspec 模块，可以调用它
    return loss_time