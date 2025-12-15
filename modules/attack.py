import torch
import torch.nn as nn
import torchaudio.transforms as T

class SimulatedAttack(nn.Module):
    def __init__(self, sample_rate=16000):
        super().__init__()
        self.sample_rate = sample_rate
        
    def forward(self, waveform, strength=1.0):
        """
        混合攻击层
        Args:
            waveform: (B, 1, T)
            strength: 攻击强度系数 0~1
        """
        # 1. 加性高斯噪声 (Additive Gaussian Noise)
        noise = torch.randn_like(waveform) * 0.01 * strength
        out_wav = waveform + noise
        
        # 2. 随机幅度缩放 (Amplitude Scaling)
        # 模拟不同录音设备的增益差异
        gain = 0.8 + torch.rand(waveform.size(0), 1, 1, device=waveform.device) * 0.4 # 0.8 ~ 1.2
        out_wav = out_wav * gain
        
        # 3. 特征丢失 (模拟有损压缩的高频丢失 - 简单实现为平均池化再上采样)
        # 这是一种可微的“低通滤波”模拟
        if strength > 0.5:
            # Downsample
            down = torch.nn.functional.avg_pool1d(out_wav, kernel_size=2, stride=2)
            # Upsample
            out_wav = torch.nn.functional.interpolate(down, scale_factor=2, mode='linear')
            
            # 修正长度 (interpolate 可能导致 1-2 个点的误差)
            if out_wav.shape[-1] != waveform.shape[-1]:
                out_wav = torch.nn.functional.pad(out_wav, (0, waveform.shape[-1] - out_wav.shape[-1]))

        return out_wav