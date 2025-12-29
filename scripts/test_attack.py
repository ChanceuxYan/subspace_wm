import os
import sys
import argparse
import random
import csv
import logging
import warnings
from pathlib import Path

# 抑制 matplotlib 和 logging 的 debug 信息（需要在导入之前设置）
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"  # 避免字体缓存警告
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
warnings.filterwarnings("ignore", message="invalid value encountered in divide")

# 设置日志级别
logging.basicConfig(level=logging.WARNING)  # 只显示 WARNING 及以上级别
logging.getLogger("matplotlib").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("matplotlib.pyplot").setLevel(logging.ERROR)

# 导入 matplotlib 并设置日志级别
import matplotlib
matplotlib.set_loglevel("ERROR")

import torch
from torch.utils.data import DataLoader, Subset, Dataset, Sampler
from collections import defaultdict
from tqdm import tqdm
import soundfile as sf

# 项目根目录
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from utils.dataset import AudioDataset
from modules.attack import (
    AdditiveNoiseModule,
    FilteringModule,
    TemporalDistortion,
    EncodecAttack,
    RVCAttackModule,
    SimulatedAttack,
)


class SpeakerAudioDataset(Dataset):
    """包装 AudioDataset，返回音频和说话人信息"""
    def __init__(self, csv_path, base_dataset):
        self.csv_path = csv_path
        self.base_dataset = base_dataset
        self.speaker_map = {}  # idx -> speaker_id
        self._load_speaker_info()
    
    def _get_file_path(self, idx):
        """获取索引对应的文件路径"""
        # 如果 base_dataset 是 Subset，需要获取原始数据集
        if isinstance(self.base_dataset, Subset):
            original_dataset = self.base_dataset.dataset
            original_idx = self.base_dataset.indices[idx]
            if hasattr(original_dataset, 'files'):
                return original_dataset.files[original_idx]
        elif hasattr(self.base_dataset, 'files'):
            return self.base_dataset.files[idx]
        return None
    
    def _load_speaker_info(self):
        """从 CSV 文件加载说话人信息"""
        try:
            with open(self.csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                
                if fieldnames:
                    # 检查是否有 speaker_id 字段
                    speaker_field = None
                    path_field = None
                    
                    for field in fieldnames:
                        if "speaker" in field.lower() or "spk" in field.lower():
                            speaker_field = field
                        if "path" in field.lower():
                            path_field = field
                    
                    # 如果没有找到，假设第一列是 speaker，第二列是 path
                    if not speaker_field:
                        speaker_field = fieldnames[0]
                    if not path_field:
                        path_field = fieldnames[1] if len(fieldnames) > 1 else fieldnames[0]
                    
                    # 建立路径到说话人的映射
                    path_to_speaker = {}
                    for row in reader:
                        path = row.get(path_field, "").strip()
                        speaker = row.get(speaker_field, "").strip()
                        if path and speaker:
                            path_to_speaker[path] = speaker
                    
                    # 建立索引到说话人的映射
                    for idx in range(len(self.base_dataset)):
                        file_path = self._get_file_path(idx)
                        if file_path:
                            # 尝试精确匹配和部分匹配
                            speaker_id = path_to_speaker.get(file_path)
                            if speaker_id is None:
                                # 尝试从路径中提取说话人ID（VCTK格式：pXXX/...）
                                parts = file_path.split("/")
                                for part in parts:
                                    if part.startswith("p") and part[1:].isdigit():
                                        speaker_id = part
                                        break
                            if speaker_id is None:
                                speaker_id = "unknown"
                        else:
                            speaker_id = "unknown"
                        self.speaker_map[idx] = speaker_id
        except Exception as e:
            print(f"Warning: Could not load speaker info from CSV: {e}")
            import traceback
            traceback.print_exc()
            # 如果加载失败，所有样本标记为 unknown
            for idx in range(len(self.base_dataset)):
                self.speaker_map[idx] = "unknown"
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        audio = self.base_dataset[idx]
        speaker_id = self.speaker_map.get(idx, "unknown")
        return audio, speaker_id


class MultiSpeakerBatchSampler(Sampler):
    """确保每个 batch 至少包含两个不同的说话人"""
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # 按说话人分组（直接从 speaker_map 获取，避免加载音频）
        self.speaker_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            speaker_id = dataset.speaker_map.get(idx, "unknown")
            self.speaker_to_indices[speaker_id].append(idx)
        
        self.speakers = list(self.speaker_to_indices.keys())
        print(f"Found {len(self.speakers)} unique speakers")
        for spk, indices in list(self.speaker_to_indices.items())[:5]:
            print(f"  {spk}: {len(indices)} samples")
        if len(self.speakers) > 5:
            print(f"  ... and {len(self.speakers) - 5} more speakers")
    
    def __iter__(self):
        # 为每个说话人创建索引列表
        speaker_indices = {spk: indices.copy() for spk, indices in self.speaker_to_indices.items()}
        
        # 打乱每个说话人的索引
        if self.shuffle:
            for spk in speaker_indices:
                random.shuffle(speaker_indices[spk])
        
        # 创建 batches
        batches = []
        all_indices = []
        
        # 确保至少有2个说话人
        if len(self.speakers) < 2:
            # 如果只有一个说话人，使用普通采样
            for idx in range(len(self.dataset)):
                all_indices.append(idx)
            if self.shuffle:
                random.shuffle(all_indices)
        else:
            # 循环使用不同说话人的样本
            max_samples = max(len(indices) for indices in speaker_indices.values())
            
            for i in range(max_samples):
                # 每次从不同说话人中选择一个样本
                available_speakers = [spk for spk in self.speakers 
                                     if len(speaker_indices[spk]) > 0]
                if len(available_speakers) < 2:
                    # 如果可用说话人少于2个，补充已用过的说话人
                    available_speakers = self.speakers
                
                # 随机选择说话人
                if self.shuffle:
                    selected_speakers = random.sample(available_speakers, 
                                                      min(len(available_speakers), self.batch_size))
                else:
                    # 循环选择
                    start_idx = i % len(available_speakers)
                    selected_speakers = []
                    for j in range(min(len(available_speakers), self.batch_size)):
                        selected_speakers.append(available_speakers[(start_idx + j) % len(available_speakers)])
                
                # 从每个选中的说话人中选择一个样本
                for spk in selected_speakers:
                    if len(speaker_indices[spk]) > 0:
                        all_indices.append(speaker_indices[spk].pop(0))
        
        # 将索引分成 batches
        for i in range(0, len(all_indices), self.batch_size):
            batch = all_indices[i:i + self.batch_size]
            # 确保 batch 中至少有两个不同的说话人
            if len(batch) >= 2:
                batch_speakers = set()
                for idx in batch:
                    speaker_id = self.dataset.speaker_map.get(idx, "unknown")
                    batch_speakers.add(speaker_id)
                
                # 如果只有一个说话人，尝试替换最后一个样本
                if len(batch_speakers) == 1 and len(all_indices) > i + len(batch):
                    # 找到下一个不同说话人的样本
                    for j in range(i + len(batch), min(i + len(batch) + 10, len(all_indices))):
                        candidate_speaker = self.dataset.speaker_map.get(all_indices[j], "unknown")
                        if candidate_speaker not in batch_speakers:
                            batch[-1] = all_indices[j]
                            all_indices[j] = all_indices[i + len(batch) - 1]
                            break
            
            if len(batch) > 0:
                batches.append(batch)
        
        if self.shuffle:
            random.shuffle(batches)
        
        for batch in batches:
            yield batch
    
    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def snr_db(x, y):
    """计算信噪比（dB）。x 为参考，y 为攻击后。"""
    noise = x - y
    power_signal = torch.mean(x ** 2, dim=[1, 2])
    power_noise = torch.mean(noise ** 2, dim=[1, 2]) + 1e-8
    snr = 10 * torch.log10(power_signal / power_noise)
    return snr


def check_gradient(attack_module, attack_name, device, sample_rate=16000):
    """检查攻击模块的梯度是否正常。
    
    Args:
        attack_module: 攻击模块实例
        attack_name: 攻击名称
        device: torch.device
        sample_rate: 采样率
    Returns:
        dict: 包含梯度检查结果的字典
    """
    attack_module = attack_module.to(device)
    
    # 创建测试输入（对于 AgainVC 需要较长的音频，至少约 1.5 秒）
    # 考虑到 trim 和 mel spectrogram 提取，需要足够的长度
    # 24000 样本 @ 16kHz = 1.5 秒，确保 trim 后仍有足够长度
    B, C, T = 2, 1, 24000  # 足够长的音频用于 AgainVC 测试
    x = torch.randn(B, C, T, device=device, requires_grad=True)
    
    result = {
        "attack_name": attack_name,
        "requires_grad": False,
        "has_gradient": False,
        "gradient_norm": None,
        "error": None,
    }
    
    try:
        # 清理之前的梯度
        if x.grad is not None:
            x.grad.zero_()
        
        # 设置为训练模式
        attack_module.train()
        
        # 前向传播
        with torch.set_grad_enabled(True):  # 确保梯度计算开启
            if isinstance(attack_module, FilteringModule):
                attacked = attack_module(x, attack_type="lowpass")
            elif isinstance(attack_module, EncodecAttack):
                # EncodecAttack 通常在 no_grad 模式下运行，可能不需要梯度
                attacked = attack_module(x, input_sr=sample_rate)
                result["note"] = "EncodecAttack 通常在 no_grad 模式下运行"
            elif isinstance(attack_module, SimulatedAttack):
                attacked = attack_module(x, strength=1.0)
            elif isinstance(attack_module, RVCAttackModule):
                # RVC 攻击通常在 no_grad 模式下运行
                attacked = attack_module(x, target_audio=None)
                result["note"] = "RVCAttackModule 通常在 no_grad 模式下运行"
            else:
                attacked = attack_module(x)
        
        # 检查输出是否需要梯度
        if attacked.requires_grad:
            result["requires_grad"] = True
            
            # 计算损失并反向传播
            loss = attacked.mean()
            loss.backward()
            
            # 检查输入是否有梯度
            if x.grad is not None:
                grad_norm = x.grad.norm().item()
                if grad_norm > 0:
                    result["has_gradient"] = True
                    result["gradient_norm"] = grad_norm
                else:
                    result["has_gradient"] = False
                    result["error"] = "梯度为零"
            else:
                result["has_gradient"] = False
                result["error"] = "输入没有梯度"
        else:
            result["requires_grad"] = False
            if "note" not in result:
                result["note"] = "输出不需要梯度（可能是黑盒攻击）"
            
    except Exception as e:
        result["error"] = str(e)
        import traceback
        result["traceback"] = traceback.format_exc()
    finally:
        # 清理梯度
        if x.grad is not None:
            x.grad.zero_()
    
    return result


def test_attack(
    attack_module,
    attack_name,
    loader,
    device,
    sample_rate=16000,
    save_dir=None,
):
    """测试单个攻击模块。
    
    Args:
        attack_module: 攻击模块实例
        attack_name: 攻击名称（用于保存和日志）
        loader: DataLoader，返回 (audio, speaker_id) 元组
        device: torch.device
        sample_rate: 采样率
        save_dir: 保存目录（可选）
    """
    attack_module = attack_module.to(device).eval()
    
    total_samples = 0
    snr_list = []
    l1_list = []
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(loader, desc=f"Testing {attack_name}")):
            # 处理 batch 数据：可能是 (audio, speaker_id) 元组或只是 audio
            if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
                wav, speaker_ids = batch_data
                speaker_ids = list(speaker_ids)  # 转换为列表
            else:
                wav = batch_data
                speaker_ids = [f"unknown_{i}" for i in range(len(wav))]
            
            wav = wav.to(device)  # (B, 1, T) or (B, C, T)
            
            # 确保形状为 (B, C, T)
            if wav.ndim == 2:
                wav = wav.unsqueeze(1)
            elif wav.ndim == 3 and wav.shape[1] != 1:
                # 如果是 (B, T, C)，转置
                wav = wav.transpose(1, 2)
            
            B = wav.shape[0]
            
            # 初始化目标说话人列表（用于保存时记录）
            target_speakers = None
            
            # 应用攻击
            try:
                if isinstance(attack_module, FilteringModule):
                    # FilteringModule 需要指定 attack_type
                    attack_type = "lowpass" if batch_idx % 2 == 0 else "highpass"
                    attacked_wav = attack_module(wav, attack_type=attack_type)
                elif isinstance(attack_module, EncodecAttack):
                    attacked_wav = attack_module(wav, input_sr=sample_rate)
                elif isinstance(attack_module, SimulatedAttack):
                    attacked_wav = attack_module(wav, strength=1.0)
                elif isinstance(attack_module, RVCAttackModule):
                    # RVC 攻击：实现不同说话人之间的转换
                    # 为每个样本选择不同的目标说话人
                    target_audio_list = []
                    target_speakers = []  # 记录每个样本实际使用的目标说话人
                    for i in range(B):
                        # 找到不同的说话人作为目标
                        source_speaker = speaker_ids[i]
                        target_speaker = None
                        target_idx = None
                        
                        # 尝试找到不同的说话人
                        for j in range(B):
                            if speaker_ids[j] != source_speaker:
                                target_speaker = speaker_ids[j]
                                target_idx = j
                                break
                        
                        # 如果找不到不同的说话人，使用循环方式（下一个样本）
                        if target_idx is None:
                            target_idx = (i + 1) % B
                            target_speaker = speaker_ids[target_idx]
                        
                        target_audio_list.append(wav[target_idx:target_idx+1])
                        target_speakers.append(target_speaker)  # 记录实际使用的目标说话人
                    
                    # 堆叠目标音频
                    target_audio = torch.cat(target_audio_list, dim=0)
                    
                    # 执行语音转换
                    attacked_wav = attack_module(wav, target_audio=target_audio)
                else:
                    attacked_wav = attack_module(wav)
            except Exception as e:
                print(f"Error applying {attack_name} to batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
            
            # 对齐长度
            orig_len = wav.shape[-1]
            attacked_len = attacked_wav.shape[-1]
            if attacked_len > orig_len:
                attacked_wav = attacked_wav[..., :orig_len]
            elif attacked_len < orig_len:
                pad_len = orig_len - attacked_len
                attacked_wav = torch.nn.functional.pad(attacked_wav, (0, pad_len))
            
            # 计算指标
            snr_batch = snr_db(wav, attacked_wav).cpu()
            l1_batch = torch.mean(torch.abs(wav - attacked_wav), dim=[1, 2]).cpu()
            
            snr_list.append(snr_batch)
            l1_list.append(l1_batch)
            total_samples += B
            
            # 保存样本（每个攻击保存前几个样本，包含说话人信息）
            if save_dir and batch_idx == 0:
                for i in range(min(B, 2)):  # 每个攻击保存前2个样本
                    source_speaker = speaker_ids[i]
                    # 获取实际使用的目标说话人（如果是 RVC 攻击，使用记录的目标说话人）
                    if isinstance(attack_module, RVCAttackModule) and target_speakers is not None:
                        target_speaker = target_speakers[i]
                    else:
                        # 对于非 RVC 攻击，找到第一个不同的说话人
                        target_speaker = source_speaker
                        for j in range(B):
                            if speaker_ids[j] != source_speaker:
                                target_speaker = speaker_ids[j]
                                break
                    
                    # 保存原始音频（源说话人）
                    sf.write(
                        os.path.join(save_dir, f"{attack_name}_sample_{i}_src_{source_speaker}_original.wav"),
                        wav[i, 0].cpu().numpy(),
                        sample_rate,
                    )
                    # 保存转换后音频（目标说话人音色）
                    sf.write(
                        os.path.join(save_dir, f"{attack_name}_sample_{i}_src_{source_speaker}_to_{target_speaker}_converted.wav"),
                        attacked_wav[i, 0].cpu().numpy(),
                        sample_rate,
                    )
    
    # 汇总指标
    snr_all = torch.cat(snr_list) if snr_list else torch.tensor([])
    l1_all = torch.cat(l1_list) if l1_list else torch.tensor([])
    
    metrics = {
        "attack_name": attack_name,
        "total_samples": total_samples,
        "snr_mean": snr_all.mean().item() if snr_all.numel() > 0 else float("nan"),
        "snr_std": snr_all.std().item() if snr_all.numel() > 0 else float("nan"),
        "snr_min": snr_all.min().item() if snr_all.numel() > 0 else float("nan"),
        "snr_max": snr_all.max().item() if snr_all.numel() > 0 else float("nan"),
        "l1_mean": l1_all.mean().item() if l1_all.numel() > 0 else float("nan"),
        "l1_std": l1_all.std().item() if l1_all.numel() > 0 else float("nan"),
    }
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Test all attack methods on audio samples")
    parser.add_argument(
        "--val_csv",
        type=str,
        default="/home/yanjunzhe/data/csvs/vctk_val.csv",
        help="Path to val.csv file (default: val.csv in current directory)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to randomly select from val.csv",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for testing",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Sample rate for audio",
    )
    parser.add_argument(
        "--max_len",
        type=int,
        default=32000,
        help="Maximum audio length in samples",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save attacked audio samples",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu), default: auto",
    )
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # 设备
    if args.device is None:
        device = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # 查找 val.csv
    val_csv_path = args.val_csv
    if not os.path.isabs(val_csv_path):
        # 尝试在当前目录和项目根目录查找
        possible_paths = [
            os.path.join(os.getcwd(), val_csv_path),
            os.path.join(ROOT, val_csv_path),
            val_csv_path,
        ]
        for path in possible_paths:
            if os.path.exists(path):
                val_csv_path = path
                break
        else:
            raise FileNotFoundError(f"val.csv not found. Tried: {possible_paths}")
    
    print(f"Loading dataset from: {val_csv_path}")
    
    # 创建基础数据集
    base_dataset = AudioDataset(
        data_sources=[val_csv_path],
        sample_rate=args.sample_rate,
        max_len=args.max_len,
    )
    
    if len(base_dataset) == 0:
        raise ValueError(f"No audio files found in {val_csv_path}")
    
    print(f"Total samples in dataset: {len(base_dataset)}")
    
    # 随机抽取指定数量的样本
    num_samples = min(args.num_samples, len(base_dataset))
    indices = random.sample(range(len(base_dataset)), num_samples)
    base_subset = Subset(base_dataset, indices)
    
    print(f"Randomly selected {num_samples} samples for testing")
    
    # 创建包含说话人信息的数据集
    speaker_dataset = SpeakerAudioDataset(val_csv_path, base_subset)
    
    # 创建自定义 Sampler，确保每个 batch 至少有两个不同说话人
    batch_sampler = MultiSpeakerBatchSampler(
        speaker_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    
    # 创建 DataLoader
    loader = DataLoader(
        speaker_dataset,
        batch_sampler=batch_sampler,
        num_workers=0,  # 设为0避免多进程问题
        pin_memory=True if device.type == "cuda" else False,
    )
    
    # 定义所有攻击方法
    attacks = []
    
    # # 1. 加性噪声攻击
    # attacks.append(("noise_white", AdditiveNoiseModule(noise_type="white", snr_min=10.0, snr_max=40.0)))
    # attacks.append(("noise_pink", AdditiveNoiseModule(noise_type="pink", snr_min=10.0, snr_max=40.0)))
    # attacks.append(("noise_mixed", AdditiveNoiseModule(noise_type="mixed", snr_min=10.0, snr_max=40.0)))
    
    # # 2. 频谱滤波攻击
    # attacks.append(("filter_lowpass", FilteringModule(sample_rate=args.sample_rate)))
    # attacks.append(("filter_highpass", FilteringModule(sample_rate=args.sample_rate)))
    
    # # 3. 时间失真攻击
    # attacks.append(("temporal_distortion", TemporalDistortion(sample_rate=args.sample_rate)))
    
    # # 4. Encodec 攻击（如果可用）
    # encodec_attack = EncodecAttack(device=device)
    # if encodec_attack.is_available:
    #     attacks.append(("encodec", encodec_attack))
    # else:
    #     print("Warning: EncodecAttack is not available, skipping")
    
    # 5. RVC 攻击 - 测试三种 VC 方法
    # FreeVC
    rvc_freevc = RVCAttackModule(vc_type="freevc", device=device)
    if rvc_freevc.is_available:
        attacks.append(("rvc_freevc", rvc_freevc))
    else:
        print("Warning: RVCAttackModule (freevc) is not available, skipping")
    
    # AgainVC
    rvc_againvc = RVCAttackModule(vc_type="againvc", device=device)
    if rvc_againvc.is_available:
        attacks.append(("rvc_againvc", rvc_againvc))
    else:
        print("Warning: RVCAttackModule (againvc) is not available, skipping")
    
    # VQMIVC
    rvc_vqmivc = RVCAttackModule(vc_type="vqmivc", device=device)
    if rvc_vqmivc.is_available:
        attacks.append(("rvc_vqmivc", rvc_vqmivc))
    else:
        print("Warning: RVCAttackModule (vqmivc) is not available, skipping")
    
    # # 6. 简易攻击
    # attacks.append(("simulated", SimulatedAttack(sample_rate=args.sample_rate)))
    
    # 检查所有攻击的梯度
    print(f"\n{'='*60}")
    print("Checking Gradients for All Attacks")
    print(f"{'='*60}\n")
    
    gradient_results = []
    for attack_name, attack_module in attacks:
        print(f"Checking gradient for: {attack_name}...", end=" ", flush=True)
        grad_result = check_gradient(attack_module, attack_name, device, args.sample_rate)
        gradient_results.append(grad_result)
        
        if grad_result.get("error"):
            print(f"ERROR: {grad_result['error']}")
        elif grad_result.get("requires_grad"):
            if grad_result.get("has_gradient"):
                print(f"✓ OK (gradient norm: {grad_result['gradient_norm']:.6f})")
            else:
                print(f"✗ WARNING: No gradient")
        else:
            note = grad_result.get("note", "Output does not require grad")
            print(f"INFO: {note}")
    
    # 打印梯度检查汇总
    print(f"\n{'='*60}")
    print("Gradient Check Summary")
    print(f"{'='*60}")
    print(f"{'Attack Name':<25} {'Requires Grad':<15} {'Has Gradient':<15} {'Gradient Norm':<15}")
    print("-" * 60)
    
    for grad_result in gradient_results:
        req_grad = "Yes" if grad_result.get("requires_grad") else "No"
        has_grad = "Yes" if grad_result.get("has_gradient") else "No"
        grad_norm = f"{grad_result.get('gradient_norm', 0):.6f}" if grad_result.get("gradient_norm") else "N/A"
        
        if grad_result.get("error"):
            req_grad = "ERROR"
            has_grad = grad_result["error"][:14] if len(grad_result["error"]) > 14 else grad_result["error"]
        
        print(f"{grad_result['attack_name']:<25} {req_grad:<15} {has_grad:<15} {grad_norm:<15}")
    
    print(f"{'='*60}\n")
    
    # 测试所有攻击
    print(f"\n{'='*60}")
    print(f"Testing {len(attacks)} attack methods")
    print(f"{'='*60}\n")
    
    all_results = []
    
    for attack_name, attack_module in attacks:
        print(f"\n--- Testing: {attack_name} ---")
        
        save_dir_attack = None
        if args.save_dir:
            save_dir_attack = os.path.join(args.save_dir, attack_name)
        
        try:
            metrics = test_attack(
                attack_module=attack_module,
                attack_name=attack_name,
                loader=loader,
                device=device,
                sample_rate=args.sample_rate,
                save_dir=save_dir_attack,
            )
            all_results.append(metrics)
            
            print(f"  Samples tested: {metrics['total_samples']}")
            print(f"  SNR: {metrics['snr_mean']:.2f} ± {metrics['snr_std']:.2f} dB "
                  f"(min: {metrics['snr_min']:.2f}, max: {metrics['snr_max']:.2f})")
            print(f"  L1: {metrics['l1_mean']:.6f} ± {metrics['l1_std']:.6f}")
            
        except Exception as e:
            print(f"  Error testing {attack_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # 打印汇总结果
    print(f"\n{'='*60}")
    print("Summary Results")
    print(f"{'='*60}")
    print(f"{'Attack Name':<25} {'Samples':<10} {'SNR (dB)':<20} {'L1':<15}")
    print("-" * 60)
    
    for metrics in all_results:
        snr_str = f"{metrics['snr_mean']:.2f} ± {metrics['snr_std']:.2f}"
        l1_str = f"{metrics['l1_mean']:.6f} ± {metrics['l1_std']:.6f}"
        print(f"{metrics['attack_name']:<25} {metrics['total_samples']:<10} {snr_str:<20} {l1_str:<15}")
    
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

