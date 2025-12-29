import logging
import random
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.fft
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as AT


logger = logging.getLogger(__name__)


# ============================================================================
# 1. 加性噪声攻击（白噪声 / 粉红噪声 / 混合）
# ============================================================================


class AdditiveNoiseModule(nn.Module):
    """基于 SNR 控制的可微加性噪声模块。

    支持：
    - 白噪声（white）
    - 粉红噪声（pink，基于 1/f 频谱，通过 FFT 生成）
    - 随机混合（mixed）

    输入张量形状统一为 (B, C, T)。
    """

    def __init__(self, snr_min: float = 10.0, snr_max: float = 40.0, noise_type: str = "mixed"):
        super().__init__()
        assert snr_max >= snr_min, "snr_max 应该 >= snr_min"
        assert noise_type in ["white", "pink", "mixed"], "noise_type 必须为 white/pink/mixed"
        self.snr_min = snr_min
        self.snr_max = snr_max
        self.noise_type = noise_type

    def _generate_pink_noise(self, x: torch.Tensor) -> torch.Tensor:
        """基于 FFT 的批次化粉红噪声生成。

        Args:
            x: (B, C, T) 与输入同形状，用于获得 batch 维度和长度。
        Returns:
            pink_noise: (B, C, T)
        """
        B, C, T = x.shape
        # 确保 FFT 长度为偶数以匹配 rfft
        fft_size = T if (T % 2 == 0) else T + 1

        # 1. 在频域生成复数白噪声 (B, C, F)
        white_noise = torch.randn(B, C, fft_size // 2 + 1, device=x.device, dtype=torch.cfloat)

        # 2. 构造 1/sqrt(f) 频谱整形
        freqs = torch.arange(1, fft_size // 2 + 2, device=x.device, dtype=torch.float32)
        scale = 1.0 / torch.sqrt(freqs)
        scale = scale.view(1, 1, -1)  # (1, 1, F)

        # 3. 频域滤波得到粉红噪声谱
        pink_spec = white_noise * scale

        # 4. 逆变换回时域
        pink_noise_full = torch.fft.irfft(pink_spec, n=fft_size, dim=-1)

        # 5. 裁剪到原始长度 T
        pink_noise = pink_noise_full[..., :T]
        return pink_noise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对一批音频添加噪声。

        Args:
            x: (B, C, T)
        Returns:
            (B, C, T)
        """
        B, C, T = x.shape

        # 随机生成目标 SNR（单位 dB），并转换为幅度比
        snr_db = torch.rand(B, 1, 1, device=x.device) * (self.snr_max - self.snr_min) + self.snr_min
        snr_factor = 10 ** (snr_db / 20.0)  # 幅度比

        if self.noise_type == "pink":
            noise = self._generate_pink_noise(x)
        elif self.noise_type == "white":
            noise = torch.randn_like(x)
        else:  # mixed
            white = torch.randn_like(x)
            pink = self._generate_pink_noise(x)
            # mask: True -> 使用白噪，False -> 使用粉红噪
            mask = (torch.rand(B, 1, 1, device=x.device) > 0.5).float()
            noise = mask * white + (1.0 - mask) * pink

        # 计算信号和噪声 RMS
        x_rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-8)
        n_rms = torch.sqrt(torch.mean(noise ** 2, dim=-1, keepdim=True) + 1e-8)

        # 调整噪声幅度以满足目标 SNR：x_rms / adjusted_n_rms = snr_factor
        adjusted_noise = noise * (x_rms / (n_rms * snr_factor))
        return x + adjusted_noise


# ============================================================================
# 2. 频谱滤波攻击（低通 / 高通）
# ============================================================================


class FilteringModule(nn.Module):
    """使用 biquad 实现的低通 / 高通滤波攻击。

    torchaudio.functional.lowpass_biquad / highpass_biquad 当前不支持
    batch-wise 不同参数，这里采用按样本循环的方式，B 一般不会太大，训练可接受。
    """

    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self.sample_rate = sample_rate

    def forward(self, x: torch.Tensor, attack_type: str = "lowpass") -> torch.Tensor:
        """对 batch 内样本进行随机低通或高通滤波。

        Args:
            x: (B, C, T)
            attack_type: "lowpass" 或 "highpass"
        Returns:
            (B, C, T)
        """
        assert attack_type in ["lowpass", "highpass"], "attack_type 必须为 lowpass/highpass"
        B, C, T = x.shape
        device = x.device

        # 优化：使用相同的截止频率处理整个batch，避免循环和CPU-GPU同步
        # 虽然降低了样本间的随机性，但大幅提升了GPU利用率
        if attack_type == "lowpass":
            # 2kHz ~ 8kHz 之间随机选择一个截止频率，整个batch使用相同值
            cutoff_freq = (torch.rand(1, device=device).item() * 6000.0 + 2000.0)
            # 批量处理整个batch，充分利用GPU并行性
            # torchaudio.functional 接受形状 (..., time)，可以处理 (B, C, T)
            out = AF.lowpass_biquad(x, self.sample_rate, cutoff_freq=cutoff_freq, Q=0.707)
        else:  # highpass
            # 50Hz ~ 500Hz 之间随机选择一个截止频率，整个batch使用相同值
            cutoff_freq = (torch.rand(1, device=device).item() * 450.0 + 50.0)
            # 批量处理整个batch
            out = AF.highpass_biquad(x, self.sample_rate, cutoff_freq=cutoff_freq, Q=0.707)

        # 防护：清理 NaN/Inf，避免后续传播
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        return out


# ============================================================================
# 3. 时间失真攻击（重采样 / 速度变化）
# ============================================================================


class TemporalDistortion(nn.Module):
    """通过重采样实现的时间尺度变化攻击（Desynchronization）。

    - 使用若干固定速度因子（例如 0.8 / 0.9 / 1.1 / 1.2）
    - 变速后对长度进行裁剪 / 填充，使输出仍为 (B, C, T)
    """

    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self.sample_rate = sample_rate

        # 事先构造多个重采样器，避免每次 forward 重新构造
        factors = [0.8, 0.9, 1.1, 1.2]
        self.resamplers = nn.ModuleDict(
            {
                f"{f:.2f}".replace(".", "_"): AT.Resample(orig_freq=sample_rate, new_freq=int(sample_rate * f))
                for f in factors
            }
        )
        self.keys: List[str] = list(self.resamplers.keys())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对一批音频施加统一的变速重采样。

        Args:
            x: (B, C, T)
        Returns:
            (B, C, T)
        """
        B, C, T = x.shape
        device = x.device

        # 优化：使用确定性选择，完全避免CPU-GPU同步和random.choice
        # 基于tensor形状（纯Python操作，不涉及GPU）选择速度因子
        # 使用形状信息生成确定性索引，确保相同形状的输入得到相同结果
        factor_idx = (B * 7 + C * 13 + T * 17) % len(self.keys)
        factor_key = self.keys[factor_idx]
        resampler = self.resamplers[factor_key].to(device)

        # (B, C, T')
        resampled = resampler(x)
        new_len = resampled.shape[-1]

        if new_len == T:
            return resampled

        out = torch.zeros_like(x)
        if new_len > T:
            # 变长：使用确定性裁剪（避免随机数生成导致的CPU-GPU同步）
            # 从中间裁剪，保持音频的主要内容
            max_start = new_len - T
            start = max_start // 2  # 从中间开始裁剪
            out = resampled[..., start : start + T]
        else:
            # 变短：前部填充，其余置零
            out[..., :new_len] = resampled

        # 防护：清理 NaN/Inf，避免后续传播
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        return out


# ============================================================================
# 4. Encodec 神经编解码攻击（可选，需 transformers 支持）
# ============================================================================


class EncodecAttack(nn.Module):
    """使用 Meta Encodec 的神经编解码攻击。

    - 通过 encode + decode 模拟极端有损压缩
    - 目前默认在 no_grad 模式下运行（不可微），主要作为黑盒环境攻击
    - 使用本地 transformers 格式的模型，支持 batch 处理
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        bandwidth: float = 6.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self._available = False

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device

        # 确定模型路径
        if model_path is None:
            # 默认路径：项目根目录下的 encodec-main/models_24k
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(
                os.path.dirname(current_dir),
                "encodec-main",
                "models_24k"
            )
        
        try:
            # 尝试设置环境变量来解决 protobuf 兼容性问题
            import os
            if "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION" not in os.environ:
                os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
            
            from transformers import EncodecModel, AutoProcessor

            # 加载模型和处理器
            self.model = EncodecModel.from_pretrained(model_path).to(device).eval()
            self.processor = AutoProcessor.from_pretrained(model_path)
            
            # 从配置获取采样率
            self.target_sr = self.processor.sampling_rate
            
            # 设置带宽（transformers 版本通过 encode 方法的 bandwidth 参数控制）
            self.bandwidth = bandwidth
            
            for p in self.model.parameters():
                p.requires_grad = False

            self._available = True
            logger.info(
                "EncodecAttack 已加载模型 %s (bandwidth=%.1f kbps, sample_rate=%d Hz)",
                model_path,
                bandwidth,
                self.target_sr,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("未能加载 Encodec 模型（%s），EncodecAttack 将被禁用: %s", model_path, e)
            import traceback
            logger.debug("详细错误信息: %s", traceback.format_exc())
            self.model = None
            self.processor = None
            self.target_sr = 24000

    @property
    def is_available(self) -> bool:
        return self._available

    def forward(self, x: torch.Tensor, input_sr: int = 16000) -> torch.Tensor:
        """前向：encode + decode + 重采样回原采样率。
        
        支持 batch 处理，自动处理不同长度的音频（通过 padding）。

        Args:
            x: (B, C, T) 输入音频张量
            input_sr: 原始采样率
        Returns:
            (B, C, T) 攻击后的音频张量
        """
        if not self._available or self.model is None or self.processor is None:
            # 如果不可用，直接返回原始信号，避免训练崩溃
            return x

        device = self._device
        B, C, T = x.shape

        # 1. 先重采样到目标采样率（在调用 processor 之前）
        if input_sr != self.target_sr:
            resampler = AT.Resample(orig_freq=input_sr, new_freq=self.target_sr).to(device)
            x_resampled = resampler(x)  # (B, C, T')
        else:
            x_resampled = x

        # 2. 转换为单声道（取平均）或保持原样
        if C > 1:
            x_mono = x_resampled.mean(dim=1, keepdim=True)  # (B, 1, T')
        else:
            x_mono = x_resampled
        
        # 3. 转换为 numpy 数组列表（processor 期望的格式）
        audio_list = []
        original_lengths = []  # 记录每个样本的原始长度（重采样后）
        for i in range(B):
            audio_np = x_mono[i, 0].detach().cpu().numpy()
            audio_list.append(audio_np)
            original_lengths.append(x_mono.shape[-1])

        # 4. 使用 processor 预处理（支持 batch，自动 padding）
        # 注意：此时音频已经是 target_sr，所以传入 target_sr
        inputs = self.processor(
            raw_audio=audio_list,
            sampling_rate=self.target_sr,  # 使用目标采样率
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs["input_values"].to(device)  # (B, 1, T'')
        padding_mask = inputs["padding_mask"].to(device) if "padding_mask" in inputs else None

        # 5. Encode + Decode（batch 处理）
        # 注意：processor 从 numpy 转换，input_values 没有梯度，所以 encode/decode 的输出也没有梯度。
        # 但我们需要保持梯度路径，使用 identity 连接：output = input + (processed - input.detach())
        # 这样输出对输入有单位梯度（1），同时 processed 部分包含攻击效果。
        # 由于模型参数已冻结（requires_grad=False），不会更新模型参数。
        with torch.no_grad():
            # Encode
            encoder_outputs = self.model.encode(
                input_values,
                padding_mask=padding_mask,
                bandwidth=self.bandwidth,
            )
            
            # Decode
            audio_values_detached = self.model.decode(
                encoder_outputs.audio_codes,
                encoder_outputs.audio_scales,
                padding_mask=padding_mask,
            )[0]  # 返回 tuple，取第一个元素
            # audio_values_detached: (B, 1, T''')，采样率为 target_sr
        
        # 6. 重采样回原始采样率（处理 detached 版本）
        if input_sr != self.target_sr:
            back_resampler = AT.Resample(orig_freq=self.target_sr, new_freq=input_sr).to(device)
            y_detached = back_resampler(audio_values_detached)
        else:
            y_detached = audio_values_detached
        # y_detached: (B, 1, T''')，采样率为 input_sr

        # 7. 对每个样本分别对齐长度到原始长度 T（处理 detached 版本）
        # 计算重采样后的原始长度（用于对齐）
        if input_sr != self.target_sr:
            # 重采样后的原始长度 = 原始长度 * (target_sr / input_sr)
            # 但我们已经重采样回 input_sr，所以应该对齐到原始 T
            # 由于 encode/decode 可能改变长度，我们需要对齐到原始 T
            target_length = T
        else:
            target_length = T
        
        outputs_detached = []
        for i in range(B):
            y_i = y_detached[i:i+1, :, :]  # (1, 1, T'''')
            y_i_len = y_i.shape[-1]
            
            if y_i_len < target_length:
                # 如果变短了，进行 padding
                pad_len = target_length - y_i_len
                y_i = torch.nn.functional.pad(y_i, (0, pad_len))
            elif y_i_len > target_length:
                # 如果变长了，进行裁剪
                y_i = y_i[..., :target_length]
            
            outputs_detached.append(y_i)
        
        # 拼接回 batch
        y_detached = torch.cat(outputs_detached, dim=0)  # (B, 1, T)
        
        # 8. 使用 identity 连接重建梯度路径
        # x_mono 是重采样到 target_sr 后的，长度是 T'（约等于 T * target_sr / input_sr）
        # y_detached 是重采样回 input_sr 后的，长度已对齐到 T
        # 我们需要将 x_mono 重采样回 input_sr 并对齐到 T，然后与 y_detached 做 identity 连接
        if input_sr != self.target_sr:
            # 将 x_mono 重采样回 input_sr
            x_mono_back_resampler = AT.Resample(orig_freq=self.target_sr, new_freq=input_sr).to(device)
            x_mono_input_sr = x_mono_back_resampler(x_mono)  # (B, 1, T'')
        else:
            x_mono_input_sr = x_mono  # (B, 1, T)
        
        # 对齐 x_mono_input_sr 的长度到 T
        x_mono_aligned = []
        for i in range(B):
            x_i = x_mono_input_sr[i:i+1, :, :]  # (1, 1, T'')
            x_i_len = x_i.shape[-1]
            if x_i_len < target_length:
                pad_len = target_length - x_i_len
                x_i = torch.nn.functional.pad(x_i, (0, pad_len))
            elif x_i_len > target_length:
                x_i = x_i[..., :target_length]
            x_mono_aligned.append(x_i)
        x_mono_aligned = torch.cat(x_mono_aligned, dim=0)  # (B, 1, T)
        
        # 使用 identity 连接：y = x_mono_aligned + (y_detached - x_mono_aligned.detach())
        # 这样 y 对 x_mono_aligned 的梯度是 1，同时 y 包含了攻击效果（来自 y_detached）
        y = x_mono_aligned + (y_detached - x_mono_aligned.detach())

        # 9. 如果原始是多声道，广播到多声道
        if C > 1:
            y = y.repeat(1, C, 1)

        return y


# ============================================================================
# 5. RVC 攻击接口（占位实现，需要用户自行集成具体库）
# ============================================================================


class RVCAttackModule(nn.Module):
    """RVC（Retrieval-based Voice Conversion）攻击接口。

    使用 cross-domain-source-speaker-verification-main 中的 VC 模型进行攻击。
    支持 FreeVC、AgainVC、VQMIVC 等模型。
    """

    @staticmethod
    def _freeze_and_train(module):
        """冻结模块参数但保持 train 模式"""
        if module is None:
            return
        module.train()
        for p in module.parameters():
            p.requires_grad = False

    def __init__(
        self,
        vc_type: str = "freevc",
        vc_config_path: Optional[str] = None,
        vc_project_root: Optional[str] = None,
        device: Optional[torch.device] = None,
        temp_dir: Optional[str] = None,
    ):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.vc_type = vc_type.lower()
        self.temp_dir = temp_dir
        
        # 确定 VC 项目根目录
        if vc_project_root is None:
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            vc_project_root = os.path.join(
                os.path.dirname(os.path.dirname(current_dir)),
                "cross-domain-source-speaker-verification-main"
            )
        self.vc_project_root = vc_project_root
        
        # 加载 VC 配置和模型
        self._available = False
        self._vc_model = None
        self._vc_config = None
        
        if vc_config_path is None:
            import os
            vc_config_path = os.path.join(
                self.vc_project_root,
                "config",
                f"{self.vc_type}.yaml"
            )
        
        try:
            self._load_vc_model(vc_config_path)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "未能加载 VC 模型（%s），RVCAttackModule 将被禁用: %s",
                self.vc_type,
                e,
            )

    def _load_vc_model(self, config_path: str):
        """加载 VC 模型"""
        import os
        import sys
        import yaml
        import tempfile
        
        # 添加 VC 项目路径
        if self.vc_project_root not in sys.path:
            sys.path.insert(0, self.vc_project_root)
        
        # 加载配置
        with open(config_path, "r", encoding="utf-8") as f:
            self._vc_config = yaml.safe_load(f)
        
        # 根据 VC 类型加载模型
        if self.vc_type == "freevc":
            self._load_freevc()
        elif self.vc_type == "againvc":
            self._load_againvc()
        elif self.vc_type == "vqmivc":
            self._load_vqmivc()
        else:
            raise ValueError(f"Unsupported VC type: {self.vc_type}")
        
        # 只有在成功加载模型后才设置为可用（_load_againvc 和 _load_vqmivc 会设置 _available = False）
        if self._available:
            logger.info("RVCAttackModule 已加载 %s 模型", self.vc_type)
        else:
            logger.info("RVCAttackModule %s 模型未加载（不可用）", self.vc_type)
    
    def _load_freevc(self):
        """加载 FreeVC 模型"""
        import sys
        import os
        
        # 解析配置路径（支持相对路径和绝对路径）
        def resolve_path(path_str):
            if not path_str:
                return path_str
            if os.path.isabs(path_str):
                return path_str
            return os.path.join(self.vc_project_root, path_str)
        
        freevc_path = os.path.join(self.vc_project_root, "freevc")
        
        # 保存当前 sys.modules 中可能冲突的模块，并临时移除
        saved_modules = {}
        conflicting_modules = ["modules", "utils", "commons", "models"]
        for mod_name in conflicting_modules:
            if mod_name in sys.modules:
                # 只保存来自当前项目目录的模块
                mod = sys.modules[mod_name]
                mod_file = getattr(mod, "__file__", None)
                if mod_file and not mod_file.startswith(freevc_path):
                    saved_modules[mod_name] = mod
                    del sys.modules[mod_name]
        
        # 确保 freevc 路径在 sys.path 的最前面
        if freevc_path in sys.path:
            sys.path.remove(freevc_path)
        sys.path.insert(0, freevc_path)
        
        try:
            # 使用 importlib 明确导入 freevc 目录下的模块
            import importlib.util
            import importlib
            
            # 先导入 freevc/modules.py（必须在导入 models 之前，因为 models 依赖它）
            modules_file = os.path.join(freevc_path, "modules.py")
            if os.path.exists(modules_file):
                spec = importlib.util.spec_from_file_location("freevc_modules", modules_file)
                freevc_modules = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(freevc_modules)
                # 确保 sys.modules 中有正确的 modules
                sys.modules["modules"] = freevc_modules
            
            # 导入 freevc/utils.py
            utils_path = os.path.join(freevc_path, "utils.py")
            spec = importlib.util.spec_from_file_location("freevc_utils", utils_path)
            freevc_utils = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(freevc_utils)
            sys.modules["utils"] = freevc_utils
            
            # 导入 freevc/commons.py（models 也依赖它）
            commons_file = os.path.join(freevc_path, "commons.py")
            if os.path.exists(commons_file):
                spec = importlib.util.spec_from_file_location("freevc_commons", commons_file)
                freevc_commons = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(freevc_commons)
                sys.modules["commons"] = freevc_commons
            
            # 导入 freevc/models.py（必须明确导入，避免使用当前项目的 models）
            models_file = os.path.join(freevc_path, "models.py")
            if os.path.exists(models_file):
                spec = importlib.util.spec_from_file_location("freevc_models", models_file)
                freevc_models = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(freevc_models)
                sys.modules["models"] = freevc_models
            
            # 现在可以安全导入其他模块（它们会使用正确的 modules/commons/utils/models）
            from models import SynthesizerTrn
            from mel_processing import mel_spectrogram_torch
            from speaker_encoder.voice_encoder import SpeakerEncoder
            from wavlm import WavLM, WavLMConfig
        finally:
            # 恢复之前保存的模块（如果需要）
            # 注意：我们不恢复 modules，因为 FreeVC 可能需要它
            pass
        
        # 解析配置文件路径
        hpfile = resolve_path(self._vc_config["hpfile"])
        hps = freevc_utils.get_hparams_from_file(hpfile)
        
        net_g = SynthesizerTrn(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model,
        ).to(self.device)
        
        model_path = resolve_path(self._vc_config["model_path"])
        freevc_utils.load_checkpoint(model_path, net_g, None, True)
        
        # 加载 WavLM
        wavlm_path = resolve_path(self._vc_config["wavlm_path"])
        checkpoint = torch.load(wavlm_path, map_location=self.device)
        cfg = WavLMConfig(checkpoint["cfg"])
        cmodel = WavLM(cfg).to(self.device)
        cmodel.load_state_dict(checkpoint["model"])
        
        smodel = None
        if hps.model.use_spk:
            speaker_encoder_path = resolve_path(self._vc_config["speaker_encoder_pt"])
            smodel = SpeakerEncoder(speaker_encoder_path)
        
        # 设置为 eval 模式并冻结参数
        net_g.eval()
        cmodel.eval()
        if smodel:
            smodel.eval()
        for p in net_g.parameters():
            p.requires_grad = False
        for p in cmodel.parameters():
            p.requires_grad = False
        if smodel:
            for p in smodel.parameters():
                p.requires_grad = False
        
        self._vc_model = {
            "net_g": net_g,
            "cmodel": cmodel,
            "smodel": smodel,
            "hps": hps,
            "freevc_utils": freevc_utils,
            "mel_spectrogram_torch": mel_spectrogram_torch,
        }
        
        # 标记为可用
        self._available = True
    
    def _load_againvc(self):
        """加载 AgainVC 模型"""
        import sys
        import os
        import types
        
        # 解析配置路径（支持相对路径和绝对路径）
        def resolve_path(path_str):
            if not path_str:
                return path_str
            if os.path.isabs(path_str):
                return path_str
            return os.path.join(self.vc_project_root, path_str)
        
        againvc_path = os.path.join(self.vc_project_root, "againvc")
        
        # 确保 againvc 路径在 sys.path 的最前面
        if againvc_path in sys.path:
            sys.path.remove(againvc_path)
        sys.path.insert(0, againvc_path)
        
        try:
            from util.config import Config as AgainConfig
            from agent.inferencer import Inferencer
            from util.mytorch import same_seeds, np2pt
            
            # 解析配置路径
            train_config_path = resolve_path(self._vc_config["config_path"])
            dsp_config_path = resolve_path(self._vc_config["dsp_config_path"])
            model_path = resolve_path(self._vc_config["model_path"])
            
            train_config = AgainConfig(train_config_path)
            dsp_config = AgainConfig(dsp_config_path)
            
            seed = self._vc_config.get("seed", 961998)
            same_seeds(seed)
            
            dummy_args = types.SimpleNamespace(
                load=model_path,
                config=train_config,
                dsp_config=dsp_config,
                device=self.device,
                seed=seed,
                njobs=self._vc_config.get("njobs", 4),
                seglen=self._vc_config.get("seglen", None),
            )
            
            inferencer = Inferencer(config=train_config, args=dummy_args)
            
            # 覆盖 step_fn，使模型保持 train() 但不计算梯度
            def train_inference_step(model_state, data):
                model = model_state["model"]
                model.to(model_state["device"])
                model.train()
                src = np2pt(data["source"]["mel"]).to(model_state["device"])
                tgt = np2pt(data["target"]["mel"]).to(model_state["device"])
                dec = model.inference(src, tgt)
                return {"dec": dec}
            
            inferencer.step_fn = train_inference_step
            self._freeze_and_train(inferencer.model_state["model"])
            
            self._vc_model = {
                "inferencer": inferencer,
                "dummy_args": dummy_args,
            }
            
            # 标记为可用
            self._available = True
        except Exception as e:  # noqa: BLE001
            logger.warning("未能加载 AgainVC 模型: %s", e)
            self._available = False
    
    def _load_vqmivc(self):
        """加载 VQMIVC 模型"""
        import sys
        import os
        
        # 解析配置路径（支持相对路径和绝对路径）
        def resolve_path(path_str):
            if not path_str:
                return path_str
            if os.path.isabs(path_str):
                return path_str
            return os.path.join(self.vc_project_root, path_str)
        
        vqmivc_path = os.path.join(self.vc_project_root, "vqmivc")
        
        # 确保 vqmivc 路径在 sys.path 的最前面
        if vqmivc_path in sys.path:
            sys.path.remove(vqmivc_path)
        sys.path.insert(0, vqmivc_path)
        
        try:
            from model_encoder import Encoder, Encoder_lf0, SpeakerEncoder as EncoderSpk
            from model_decoder import Decoder_ac
            from spectrogram import logmelspectrogram
            import numpy as np
            
            # 解析配置路径
            model_path = resolve_path(self._vc_config["model_path"])
            mel_stats_path = resolve_path(self._vc_config["mel_stats_path"])
            
            # 加载模型
            encoder = Encoder(
                in_channels=self._vc_config.get("in_channels", 80),
                channels=self._vc_config.get("channels", 512),
                n_embeddings=self._vc_config.get("n_embeddings", 512),
                z_dim=self._vc_config.get("z_dim", 64),
                c_dim=self._vc_config.get("c_dim", 256),
            ).to(self.device)
            encoder_lf0 = Encoder_lf0().to(self.device)
            encoder_spk = EncoderSpk().to(self.device)
            decoder = Decoder_ac(dim_neck=self._vc_config.get("dim_neck", 64)).to(self.device)
            
            checkpoint = torch.load(model_path, map_location=self.device)
            encoder.load_state_dict(checkpoint["encoder"])
            encoder_spk.load_state_dict(checkpoint["encoder_spk"])
            decoder.load_state_dict(checkpoint["decoder"])
            
            # 加载 mel stats
            mel_stats = np.load(mel_stats_path)
            mean, std = mel_stats[0], mel_stats[1]
            
            # 设置为 eval 模式并冻结参数
            self._freeze_and_train(encoder)
            self._freeze_and_train(encoder_lf0)
            self._freeze_and_train(encoder_spk)
            self._freeze_and_train(decoder)
            
            # 加载 vocoder（如果配置中有）
            vocoder = None
            vocoder_config = None
            if "vocoder_path" in self._vc_config:
                try:
                    vocoder_path = resolve_path(self._vc_config["vocoder_path"])
                    # 尝试加载 vocoder 配置文件（通常在 checkpoint 同目录下）
                    vocoder_config_path = os.path.join(os.path.dirname(vocoder_path), "config.yml")
                    if os.path.exists(vocoder_config_path):
                        import yaml
                        with open(vocoder_config_path, "r") as f:
                            vocoder_config = yaml.safe_load(f)
                    else:
                        # 如果找不到配置文件，使用默认配置
                        vocoder_config = {
                            "generator_params": {
                                "in_channels": 80,
                                "out_channels": 1,
                                "kernel_size": 7,
                                "layers": 30,
                                "stacks": 3,
                                "residual_channels": 64,
                                "gate_channels": 128,
                                "skip_channels": 64,
                                "aux_channels": 80,
                                "aux_context_window": 2,
                                "dropout": 0.0,
                                "bias": True,
                                "use_weight_norm": True,
                            },
                            "sampling_rate": 16000,
                        }
                    
                    # 添加 parallel_wavegan 到路径
                    parallel_wavegan_path = os.path.join(vqmivc_path, "ParallelWaveGAN")
                    if parallel_wavegan_path not in sys.path:
                        sys.path.insert(0, parallel_wavegan_path)
                    
                    from parallel_wavegan.utils import load_model
                    vocoder = load_model(vocoder_path, vocoder_config)
                    vocoder.remove_weight_norm()
                    vocoder = vocoder.eval().to(self.device)
                    # 冻结 vocoder 参数
                    self._freeze_and_train(vocoder)
                    logger.info("VQMIVC 已加载 vocoder 模型")
                except Exception as e:  # noqa: BLE001
                    logger.warning("未能加载 VQMIVC vocoder 模型，将使用 mel-to-wav 的简化转换: %s", e)
                    vocoder = None
            
            self._vc_model = {
                "encoder": encoder,
                "encoder_lf0": encoder_lf0,
                "encoder_spk": encoder_spk,
                "decoder": decoder,
                "mean": mean,
                "std": std,
                "logmelspectrogram": logmelspectrogram,
                "vocoder": vocoder,
                "vocoder_config": vocoder_config,
            }
            
            # 标记为可用
            self._available = True
        except Exception as e:  # noqa: BLE001
            logger.warning("未能加载 VQMIVC 模型: %s", e)
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def forward(self, x: torch.Tensor, target_audio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """对输入音频应用 VC 转换攻击。

        Args:
            x: (B, C, T) 输入音频
            target_audio: (B, C, T) 目标说话人音频（可选，如果为 None 则使用 x 自身）
        Returns:
            (B, C, T) 转换后的音频
        """
        if not self._available or self._vc_model is None:
            return x
        
        if self.vc_type == "freevc":
            return self._forward_freevc(x, target_audio)
        elif self.vc_type == "againvc":
            return self._forward_againvc(x, target_audio)
        elif self.vc_type == "vqmivc":
            return self._forward_vqmivc(x, target_audio)
        else:
            logger.warning("VC type %s not implemented in forward", self.vc_type)
            return x
    
    def _forward_freevc(self, x: torch.Tensor, target_audio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """FreeVC 前向传播"""
        import librosa
        from scipy.io.wavfile import write
        import tempfile
        import os
        
        model_dict = self._vc_model
        net_g = model_dict["net_g"]
        cmodel = model_dict["cmodel"]
        smodel = model_dict["smodel"]
        hps = model_dict["hps"]
        freevc_utils = model_dict["freevc_utils"]
        mel_spectrogram_torch = model_dict["mel_spectrogram_torch"]
        
        B, C, T = x.shape
        device = x.device
        
        # 如果没有提供 target_audio，使用输入音频自身（自转换）
        if target_audio is None:
            target_audio = x
        
        # 创建临时目录
        if self.temp_dir is None:
            temp_dir = tempfile.mkdtemp(prefix="rvc_attack_")
        else:
            temp_dir = self.temp_dir
            os.makedirs(temp_dir, exist_ok=True)
        
        try:
            outputs = []
            for i in range(B):
                # 保存临时文件
                src_path = os.path.join(temp_dir, f"src_{i}.wav")
                tgt_path = os.path.join(temp_dir, f"tgt_{i}.wav")
                
                # 转换为 numpy 并保存（需要 detach 以支持梯度计算）
                # 严格按照 integrated_vc_batch.py 的方式：直接保存，不做额外归一化
                src_np = x[i, 0].detach().cpu().numpy()
                tgt_np = target_audio[i, 0].detach().cpu().numpy()
                
                # 保存为 wav 文件，使用原始数值（浮点数）
                # integrated_vc_batch.py 中直接使用 write() 保存浮点数，不做归一化
                # scipy.io.wavfile.write() 会自动处理浮点数到 int16 的转换
                write(src_path, hps.data.sampling_rate, src_np)
                write(tgt_path, hps.data.sampling_rate, tgt_np)
                
                # 加载并处理目标音频
                wav_tgt, _ = librosa.load(tgt_path, sr=hps.data.sampling_rate)
                wav_tgt, _ = librosa.effects.trim(wav_tgt, top_db=20)
                
                if hps.model.use_spk and smodel:
                    g_tgt = torch.from_numpy(smodel.embed_utterance(wav_tgt)).unsqueeze(0).to(device)
                    mel_tgt = None
                else:
                    wav_tgt_tensor = torch.from_numpy(wav_tgt).unsqueeze(0).to(device)
                    mel_tgt = mel_spectrogram_torch(
                        wav_tgt_tensor,
                        hps.data.filter_length,
                        hps.data.n_mel_channels,
                        hps.data.sampling_rate,
                        hps.data.hop_length,
                        hps.data.win_length,
                        hps.data.mel_fmin,
                        hps.data.mel_fmax,
                    )
                    g_tgt = None
                
                # 加载并处理源音频
                wav_src, _ = librosa.load(src_path, sr=hps.data.sampling_rate)
                wav_src_tensor = torch.from_numpy(wav_src).unsqueeze(0).to(device)
                c = freevc_utils.get_content(cmodel, wav_src_tensor)
                
                # 推理（虽然模型参数已冻结，但我们需要允许梯度流动）
                # 注意：由于文件 I/O 和模型推理使用 detach，我们需要使用 identity 连接重建梯度路径
                with torch.no_grad():
                    if hps.model.use_spk and smodel:
                        audio = net_g.infer(c, g=g_tgt)
                    else:
                        audio = net_g.infer(c, mel=mel_tgt)
                    audio_np = audio[0][0].data.cpu().float().numpy()
                
                # 转换为张量（detached，没有梯度）
                # 严格按照 integrated_vc_batch.py：直接使用 audio，不做任何重采样或对齐
                audio_tensor_detached = torch.from_numpy(audio_np).unsqueeze(0).unsqueeze(0).to(device)
                
                # 使用 identity 连接重建梯度路径
                # 输入是 x[i:i+1, :, :]，长度是 T
                # 使用 identity 连接：output = input + (processed - input.detach())
                x_i_original = x[i:i+1, :, :]  # (1, C, T)
                # 如果原始是多声道，取平均为单声道用于对齐
                if C > 1:
                    x_i_mono = x_i_original.mean(dim=1, keepdim=True)  # (1, 1, T)
                else:
                    x_i_mono = x_i_original  # (1, 1, T)
                
                # 对齐 audio_tensor_detached 和 x_i_mono 的长度
                # 为了能够拼接 batch，所有输出必须对齐到原始输入长度 T
                audio_len = audio_tensor_detached.shape[-1]
                target_len = x_i_mono.shape[-1]  # T
                
                if audio_len < target_len:
                    # 如果输出更短，填充到目标长度
                    pad_len = target_len - audio_len
                    audio_tensor_detached = torch.nn.functional.pad(audio_tensor_detached, (0, pad_len))
                    audio_tensor = x_i_mono + (audio_tensor_detached - x_i_mono.detach())
                elif audio_len > target_len:
                    # 如果输出更长，截断到目标长度
                    audio_tensor_detached_aligned = audio_tensor_detached[..., :target_len]
                    audio_tensor = x_i_mono + (audio_tensor_detached_aligned - x_i_mono.detach())
                else:
                    # 长度相同，直接使用
                    audio_tensor = x_i_mono + (audio_tensor_detached - x_i_mono.detach())
                
                # 如果原始是多声道，广播回多声道
                if C > 1:
                    audio_tensor = audio_tensor.repeat(1, C, 1)
                
                outputs.append(audio_tensor)
            
            # 拼接 batch（现在所有输出长度都是 T，可以安全拼接）
            result = torch.cat(outputs, dim=0)  # (B, 1, T)
            
            # 如果原始是立体声，广播到多声道
            if C > 1:
                result = result.repeat(1, C, 1)
            
            return result
            
        except Exception as e:  # noqa: BLE001
            logger.error("VC 转换失败: %s", e)
            return x
        finally:
            # 清理临时文件
            if self.temp_dir is None:
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass
    
    def _forward_againvc(self, x: torch.Tensor, target_audio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """AgainVC 前向传播"""
        import tempfile
        import os
        import soundfile as sf
        
        model_dict = self._vc_model
        inferencer = model_dict["inferencer"]
        dummy_args = model_dict["dummy_args"]
        
        B, C, T = x.shape
        device = x.device
        
        # 如果没有提供 target_audio，使用输入音频自身（自转换）
        if target_audio is None:
            target_audio = x
        
        # 创建临时目录
        if self.temp_dir is None:
            temp_dir = tempfile.mkdtemp(prefix="againvc_attack_")
        else:
            temp_dir = os.path.join(self.temp_dir, "againvc")
            os.makedirs(temp_dir, exist_ok=True)
        
        try:
            outputs = []
            for i in range(B):
                # 保存临时文件
                src_path = os.path.join(temp_dir, f"src_{i}.wav")
                tgt_path = os.path.join(temp_dir, f"tgt_{i}.wav")
                out_path = os.path.join(temp_dir, f"out_{i}.wav")
                
                # 转换为 numpy 并保存（需要 detach 以支持梯度计算）
                # 严格按照 integrated_vc_batch.py 的方式：直接保存，不做额外归一化或重采样
                src_np = x[i, 0].detach().cpu().numpy()
                tgt_np = target_audio[i, 0].detach().cpu().numpy()
                
                # 保存为 wav 文件（完全按照 integrated_vc_batch.py 的方式）
                # integrated_vc_batch.py 中直接使用文件路径，不做任何预处理
                # 使用输入音频的原始采样率（假设是 16kHz）
                input_sr = 16000
                sf.write(src_path, src_np, input_sr)
                sf.write(tgt_path, tgt_np, input_sr)
                
                # 使用 inferencer 进行转换（完全按照 integrated_vc_batch.py 的方式）
                # 注意：seglen 可能为 None，直接传递，不要转换为 0
                # 临时重定向 stdout 以避免 AgainVC 内部 print(seglen) 的输出
                import sys
                from io import StringIO
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                try:
                    inferencer.inference(
                        source_path=src_path,
                        target_path=tgt_path,
                        out_path=temp_dir,
                        target_root=os.path.dirname(tgt_path),
                        seglen=dummy_args.seglen,  # 直接传递，可能是 None
                        cnt=i,
                    )
                except Exception as e:  # noqa: BLE001
                    # 如果转换失败，记录错误但继续处理（会在外层捕获）
                    logger.warning(f"AgainVC inference 失败 (样本 {i}): {e}")
                    raise
                finally:
                    sys.stdout = old_stdout
                
                # 查找输出文件（inferencer 会生成特定名称的文件）
                # 通常格式为：source_filename_to_target_filename.wav
                src_basename = os.path.splitext(os.path.basename(src_path))[0]
                tgt_basename = os.path.splitext(os.path.basename(tgt_path))[0]
                expected_out = os.path.join(temp_dir, f"{src_basename}_to_{tgt_basename}.wav")
                
                if not os.path.exists(expected_out):
                    # 尝试查找其他可能的输出文件名
                    out_files = [f for f in os.listdir(temp_dir) if f.endswith(".wav") and f.startswith(src_basename)]
                    if out_files:
                        expected_out = os.path.join(temp_dir, out_files[0])
                    else:
                        logger.warning(f"未找到 AgainVC 输出文件，跳过样本 {i}")
                        outputs.append(x[i:i+1, :, :])
                        continue
                
                # 加载转换后的音频（detached，没有梯度）
                # 严格按照 integrated_vc_batch.py：直接使用输出文件，不做任何重采样或对齐
                audio_np, sr = sf.read(expected_out)
                audio_tensor_detached = torch.from_numpy(audio_np).float().unsqueeze(0).unsqueeze(0).to(device)
                
                # 使用 identity 连接重建梯度路径
                x_i_original = x[i:i+1, :, :]  # (1, C, T)
                if C > 1:
                    x_i_mono = x_i_original.mean(dim=1, keepdim=True)  # (1, 1, T)
                else:
                    x_i_mono = x_i_original  # (1, 1, T)
                
                # 对齐 audio_tensor_detached 和 x_i_mono 的长度
                # 为了能够拼接 batch，所有输出必须对齐到原始输入长度 T
                audio_len = audio_tensor_detached.shape[-1]
                target_len = x_i_mono.shape[-1]  # T
                
                if audio_len < target_len:
                    # 如果输出更短，填充到目标长度
                    pad_len = target_len - audio_len
                    audio_tensor_detached = torch.nn.functional.pad(audio_tensor_detached, (0, pad_len))
                    audio_tensor = x_i_mono + (audio_tensor_detached - x_i_mono.detach())
                elif audio_len > target_len:
                    # 如果输出更长，截断到目标长度
                    audio_tensor_detached_aligned = audio_tensor_detached[..., :target_len]
                    audio_tensor = x_i_mono + (audio_tensor_detached_aligned - x_i_mono.detach())
                else:
                    # 长度相同，直接使用
                    audio_tensor = x_i_mono + (audio_tensor_detached - x_i_mono.detach())
                
                # 如果原始是多声道，广播回多声道
                if C > 1:
                    audio_tensor = audio_tensor.repeat(1, C, 1)
                
                outputs.append(audio_tensor)
            
            # 拼接 batch（现在所有输出长度都是 T，可以安全拼接）
            result = torch.cat(outputs, dim=0) if outputs else x
            
            # 如果原始是立体声，广播到多声道
            if C > 1:
                result = result.repeat(1, C, 1)
            
            return result
            
        except Exception as e:  # noqa: BLE001
            logger.error("AgainVC 转换失败: %s", e)
            import traceback
            logger.debug(traceback.format_exc())
            return x
        finally:
            # 清理临时文件
            if self.temp_dir is None:
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass
    
    def _forward_vqmivc(self, x: torch.Tensor, target_audio: Optional[torch.Tensor] = None) -> torch.Tensor:
        """VQMIVC 前向传播"""
        import tempfile
        import os
        import soundfile as sf
        import resampy
        import pyworld as pw
        import numpy as np
        
        model_dict = self._vc_model
        encoder = model_dict["encoder"]
        encoder_lf0 = model_dict["encoder_lf0"]
        encoder_spk = model_dict["encoder_spk"]
        decoder = model_dict["decoder"]
        mean = model_dict["mean"]
        std = model_dict["std"]
        logmelspectrogram = model_dict["logmelspectrogram"]
        vocoder = model_dict.get("vocoder", None)
        vocoder_config = model_dict.get("vocoder_config", None)
        
        B, C, T = x.shape
        device = x.device
        
        # 如果没有提供 target_audio，使用输入音频自身（自转换）
        if target_audio is None:
            target_audio = x
        
        # 创建临时目录
        if self.temp_dir is None:
            temp_dir = tempfile.mkdtemp(prefix="vqmivc_attack_")
        else:
            temp_dir = os.path.join(self.temp_dir, "vqmivc")
            os.makedirs(temp_dir, exist_ok=True)
        
        try:
            outputs = []
            for i in range(B):
                # 保存临时文件
                src_path = os.path.join(temp_dir, f"src_{i}.wav")
                tgt_path = os.path.join(temp_dir, f"tgt_{i}.wav")
                
                # 转换为 numpy 并保存（需要 detach 以支持梯度计算）
                # 严格按照 integrated_vc_batch.py 的方式：直接保存，不做额外处理
                src_np = x[i, 0].detach().cpu().numpy()
                tgt_np = target_audio[i, 0].detach().cpu().numpy()
                
                # 保存为 wav 文件（VQMIVC 期望 16000 Hz）
                # 注意：integrated_vc_batch.py 中直接使用文件路径，音频格式由原始文件决定
                # 我们这里保存时使用原始数值，不做归一化或裁剪
                sample_rate = 16000
                sf.write(src_path, src_np, sample_rate)
                sf.write(tgt_path, tgt_np, sample_rate)
                
                # 提取特征（完全按照 integrated_vc_batch.py 中的 extract_logmel 逻辑）
                def extract_logmel(wav_path, mean, std, sr=16000):
                    wav, fs = sf.read(wav_path)
                    if fs != sr:
                        wav = resampy.resample(wav, fs, sr, axis=0)
                        fs = sr
                    peak = np.abs(wav).max()
                    if peak > 1.0:
                        wav /= peak
                    mel = logmelspectrogram(
                        x=wav,
                        fs=fs,
                        n_mels=80,
                        n_fft=400,
                        n_shift=160,
                        win_length=400,
                        window="hann",
                        fmin=80,
                        fmax=7600,
                    )
                    mel = (mel - mean) / (std + 1e-8)
                    tlen = mel.shape[0]
                    frame_period = 160 / fs * 1000
                    f0, timeaxis = pw.dio(wav.astype("float64"), fs, frame_period=frame_period)
                    f0 = pw.stonemask(wav.astype("float64"), f0, timeaxis, fs)
                    f0 = f0[:tlen].reshape(-1).astype("float32")
                    nonzeros = np.nonzero(f0)[0]  # 获取索引数组
                    lf0 = f0.copy()
                    if len(nonzeros) > 0:
                        lf0[nonzeros] = np.log(f0[nonzeros])
                        mean_f0, std_f0 = np.mean(lf0[nonzeros]), np.std(lf0[nonzeros])
                        if std_f0 > 0:
                            lf0[nonzeros] = (lf0[nonzeros] - mean_f0) / (std_f0 + 1e-8)
                        else:
                            lf0[nonzeros] = lf0[nonzeros] - mean_f0
                    # 如果没有有效的 F0，lf0 保持为 0
                    return mel, lf0
                
                # 提取特征
                src_mel, src_lf0 = extract_logmel(src_path, mean, std)
                ref_mel, _ = extract_logmel(tgt_path, mean, std)
                
                # 转换为张量
                src_mel = torch.FloatTensor(src_mel.T).unsqueeze(0).to(device)
                src_lf0 = torch.FloatTensor(src_lf0).unsqueeze(0).to(device)
                ref_mel = torch.FloatTensor(ref_mel.T).unsqueeze(0).to(device)
                
                # 推理（虽然模型参数已冻结，但我们需要允许梯度流动）
                # 注意：由于文件 I/O 和模型推理使用 detach，我们需要使用 identity 连接重建梯度路径
                with torch.no_grad():
                    z, _, _, _ = encoder.encode(src_mel)
                    lf0_embs = encoder_lf0(src_lf0)
                    spk_emb = encoder_spk(ref_mel)
                    mel_output_tensor = decoder(z, lf0_embs, spk_emb)  # (1, T_mel, 80) - 注意：decoder 输出是 (B, T, C)
                    mel_output = mel_output_tensor.squeeze(0).detach().cpu().numpy()  # (T_mel, 80)
                
                # 使用 vocoder 将 mel spectrogram 转换为音频
                if vocoder is not None:
                    try:
                        # mel_output 的形状是 (T_mel, 80)，即 (T, C)
                        # vocoder.inference 期望 c 的形状是 (T', C)，即 (T_mel, 80)
                        # 所以不需要转置，直接使用
                        mel_for_vocoder = torch.FloatTensor(mel_output).to(device)  # (T_mel, 80)
                        
                        # vocoder.inference 期望 c 是 (T', C) 格式，并且 normalize_before=False（因为已经归一化过）
                        with torch.no_grad():
                            audio_np = vocoder.inference(c=mel_for_vocoder, normalize_before=False).view(-1).cpu().numpy()
                        
                        # 转换为 tensor
                        # 严格按照 integrated_vc_batch.py：直接使用 vocoder 输出，不做任何重采样或对齐
                        audio_tensor_detached = torch.from_numpy(audio_np).float().unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, T_audio)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("VQMIVC vocoder 转换失败，返回原始输入: %s", e)
                        audio_tensor_detached = None
                else:
                    logger.warning("VQMIVC vocoder 未加载，返回原始输入")
                    audio_tensor_detached = None
                
                if audio_tensor_detached is not None:
                    # 使用 identity 连接重建梯度路径
                    x_i_original = x[i:i+1, :, :]  # (1, C, T)
                    if C > 1:
                        x_i_mono = x_i_original.mean(dim=1, keepdim=True)  # (1, 1, T)
                    else:
                        x_i_mono = x_i_original  # (1, 1, T)
                    
                    # 对齐 audio_tensor_detached 和 x_i_mono 的长度
                    # 为了能够拼接 batch，所有输出必须对齐到原始输入长度 T
                    audio_len = audio_tensor_detached.shape[-1]
                    target_len = x_i_mono.shape[-1]  # T
                    
                    if audio_len < target_len:
                        # 如果输出更短，填充到目标长度
                        pad_len = target_len - audio_len
                        audio_tensor_detached = torch.nn.functional.pad(audio_tensor_detached, (0, pad_len))
                        audio_tensor = x_i_mono + (audio_tensor_detached - x_i_mono.detach())
                    elif audio_len > target_len:
                        # 如果输出更长，截断到目标长度
                        audio_tensor_detached_aligned = audio_tensor_detached[..., :target_len]
                        audio_tensor = x_i_mono + (audio_tensor_detached_aligned - x_i_mono.detach())
                    else:
                        # 长度相同，直接使用
                        audio_tensor = x_i_mono + (audio_tensor_detached - x_i_mono.detach())
                    
                    # 如果原始是多声道，广播回多声道
                    if C > 1:
                        audio_tensor = audio_tensor.repeat(1, C, 1)
                    
                    outputs.append(audio_tensor)
                else:
                    # 如果 vocoder 不可用，返回原始输入（对齐到 T）
                    outputs.append(x[i:i+1, :, :])
            
            # 拼接 batch（现在所有输出长度都是 T，可以安全拼接）
            result = torch.cat(outputs, dim=0) if outputs else x
            
            # 如果原始是立体声，广播到多声道
            if C > 1:
                result = result.repeat(1, C, 1)
            
            return result
            
        except Exception as e:  # noqa: BLE001
            logger.error("VQMIVC 转换失败: %s", e)
            import traceback
            logger.debug(traceback.format_exc())
            return x
        finally:
            # 清理临时文件
            if self.temp_dir is None:
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass


# ============================================================================
# 6. 综合调度模块：AudioAttackLayer
# ============================================================================


class AudioAttackLayer(nn.Module):
    """综合多种攻击的统一调度模块。

    设计目标：
    - 支持 batch 级别的按比例选择攻击方式
    - 每个样本在一个 forward 中至多应用一种攻击（互斥）
    - 接口简单：传入 (B, C, T) 波形，输出同形状被攻击后的波形

    示例配置：
    ```python
    config = {
        "noise": {"prob": 0.5, "snr_min": 10, "snr_max": 40, "noise_type": "mixed"},
        "filter": {"prob": 0.3},
        "time": {"prob": 0.1},
        "encodec": {"prob": 0.05},
        "rvc": {"prob": 0.05, "model_path": "path/to/rvc.pth"},
    }
    layer = AudioAttackLayer(sample_rate=16000, config=config)
    attacked = layer(waveform)
    ```
    """

    def __init__(self, sample_rate: int = 16000, config: Optional[Dict] = None):
        super().__init__()
        self.sample_rate = sample_rate
        self.config = config or {}

        # 子模块初始化
        noise_cfg = self.config.get("noise", {})
        self.noise_module = AdditiveNoiseModule(
            snr_min=noise_cfg.get("snr_min", 10.0),
            snr_max=noise_cfg.get("snr_max", 40.0),
            noise_type=noise_cfg.get("noise_type", "mixed"),
        )

        self.filter_module = FilteringModule(sample_rate=sample_rate)
        self.time_module = TemporalDistortion(sample_rate=sample_rate)

        # Encodec（可选）
        self.encodec_module: Optional[EncodecAttack]
        if "encodec" in self.config and self.config["encodec"].get("prob", 0.0) > 0.0:
            encodec_cfg = self.config["encodec"]
            # 获取 device（如果配置中有）
            device_for_encodec = None
            if "device" in encodec_cfg:
                device_for_encodec = torch.device(encodec_cfg["device"])
            self.encodec_module = EncodecAttack(
                model_path=encodec_cfg.get("model_path"),  # 默认会自动查找 models_24k
                bandwidth=encodec_cfg.get("bandwidth", 6.0),
                device=device_for_encodec,
            )
            if not self.encodec_module.is_available:
                logger.warning("EncodecAttack 不可用，encodec 概率将视为 0")
        else:
            self.encodec_module = None

        # RVC（可选）
        self.rvc_module: Optional[RVCAttackModule]
        if "rvc" in self.config and self.config["rvc"].get("prob", 0.0) > 0.0:
            rvc_cfg = self.config["rvc"]
            # 获取 device（如果配置中有）
            device_for_rvc = None
            if "device" in rvc_cfg:
                device_for_rvc = torch.device(rvc_cfg["device"])
            self.rvc_module = RVCAttackModule(
                vc_type=rvc_cfg.get("vc_type", "freevc"),
                vc_config_path=rvc_cfg.get("vc_config_path"),
                vc_project_root=rvc_cfg.get("vc_project_root"),
                device=device_for_rvc,
                temp_dir=rvc_cfg.get("temp_dir"),
            )
            if not self.rvc_module.is_available:
                logger.warning("RVCAttackModule 不可用，rvc 概率将视为 0")
        else:
            self.rvc_module = None

    def forward(self, x: torch.Tensor, input_sr: Optional[int] = None) -> torch.Tensor:
        """对输入 batch 进行按比例随机攻击。

        Args:
            x: (B, C, T)
            input_sr: 输入音频采样率，若为 None 则使用初始化时的 sample_rate
        Returns:
            attacked_x: (B, C, T)
        """
        if x.ndim != 3:
            raise ValueError(f"AudioAttackLayer 期望输入形状为 (B, C, T)，但得到 {tuple(x.shape)}")

        B, C, T = x.shape
        out = x.clone()
        device = x.device
        sr = input_sr or self.sample_rate

        # 攻击类型列表
        attack_types = ["none", "noise", "filter", "time", "encodec", "rvc"]

        # 从配置中提取概率（未配置的默认为 0）
        def p(name: str) -> float:
            if name == "none":
                return float(self.config.get("none", {}).get("prob", 0.0))
            if name not in self.config:
                return 0.0
            return float(self.config[name].get("prob", 0.0))

        weights = [p("none"), p("noise"), p("filter"), p("time"), p("encodec"), p("rvc")]
        total = sum(weights)
        if total <= 0:
            # 未配置任何攻击时，默认 100% 通过（none）
            return out

        probs = [w / total for w in weights]

        # 为 batch 中每个样本独立采样攻击类型
        choices = random.choices(attack_types, weights=probs, k=B)

        # 按攻击类型分组样本索引
        indices: Dict[str, List[int]] = {k: [] for k in attack_types}
        for idx, c in enumerate(choices):
            indices[c].append(idx)

        # 实际执行各类攻击（同类型样本打包处理，提升并行效率）
        if indices["noise"]:
            idx = indices["noise"]
            out[idx] = self.noise_module(out[idx])

        if indices["filter"]:
            idx = indices["filter"]
            # 对整个组随机选择 lowpass / highpass
            ftype = "lowpass" if random.random() > 0.5 else "highpass"
            out[idx] = self.filter_module(out[idx], attack_type=ftype)

        if indices["time"]:
            idx = indices["time"]
            out[idx] = self.time_module(out[idx])

        if indices["encodec"] and self.encodec_module is not None and self.encodec_module.is_available:
            idx = indices["encodec"]
            # Encodec 计算较重，建议训练时将其 prob 设得较小
            out[idx] = self.encodec_module(out[idx], input_sr=sr)

        if indices["rvc"] and self.rvc_module is not None:
            idx = indices["rvc"]
            out[idx] = self.rvc_module(out[idx])

        return out


# ============================================================================
# 7. 兼容：保留原先简单的 SimulatedAttack 接口
# ============================================================================


class SimulatedAttack(nn.Module):
    """向后兼容的简易混合攻击层。

    与原项目中的实现保持兼容：
    - 白噪声 + 随机增益 + 简单低通（池化 + 上采样）
    """

    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self.sample_rate = sample_rate

    def forward(self, waveform: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        """简易攻击：高斯噪声 + 幅度缩放 + 低通近似。

        Args:
            waveform: (B, C, T)
            strength: 攻击强度系数 0~1
        Returns:
            (B, C, T)
        """
        if waveform.ndim != 3:
            raise ValueError(f"SimulatedAttack 期望输入形状为 (B, C, T)，但得到 {tuple(waveform.shape)}")

        B, C, T = waveform.shape

        # 1. 加性高斯噪声
        noise = torch.randn_like(waveform) * 0.01 * strength
        out_wav = waveform + noise

        # 2. 随机幅度缩放（模拟设备增益差）
        gain = 0.8 + torch.rand(B, 1, 1, device=waveform.device) * 0.4  # 0.8 ~ 1.2
        out_wav = out_wav * gain

        # 3. 简单低通过平均池化 + 线性上采样模拟
        if strength > 0.5:
            # Downsample
            down = torch.nn.functional.avg_pool1d(out_wav, kernel_size=2, stride=2)
            # Upsample
            up = torch.nn.functional.interpolate(down, scale_factor=2, mode="linear", align_corners=False)

            # 长度对齐
            if up.shape[-1] < T:
                pad_len = T - up.shape[-1]
                up = torch.nn.functional.pad(up, (0, pad_len))
            elif up.shape[-1] > T:
                up = up[..., :T]
            out_wav = up

        return out_wav
