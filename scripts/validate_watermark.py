import os
import sys
import argparse
import math
import random

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import soundfile as sf

# 项目根目录
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

# FACodec 官方实现路径
FACODEC_ROOT = os.path.join(ROOT, "facodec", "naturalspeech3_facodec")
if FACODEC_ROOT not in sys.path:
    sys.path.append(FACODEC_ROOT)

from ns3_codec import FACodecEncoder, FACodecDecoder  # noqa: E402
from modules.decomposition import MatrixDecomposition  # noqa: E402
from utils.dataset import AudioDataset  # noqa: E402
from models import WatermarkEncoder, WatermarkDecoder, apply_film  # noqa: E402
from utils.wm import sample_payload_batch, masked_bit_accuracy  # noqa: E402

# =============================================================================
# 与训练脚本保持一致的 FACodec monkey patch（修复 inplace 报错）
# 仅用于向前推理，不影响数值结果
# =============================================================================
import torch.nn.functional as F  # noqa: E402
from ns3_codec.alias_free_torch.resample import UpSample1d  # noqa: E402
from ns3_codec.alias_free_torch.filter import LowPassFilter1d  # noqa: E402


def _upsample_forward_patched(self, x):
    _, C, _ = x.shape
    x = F.pad(x, (self.pad, self.pad), mode="replicate")
    f = self.filter.clone()
    x = self.ratio * torch.nn.functional.conv_transpose1d(
        x, f.expand(C, -1, -1), stride=self.stride, groups=C
    )
    x = x[..., self.pad_left : -self.pad_right]
    return x


def _lowpass_forward_patched(self, x):
    _, C, _ = x.shape
    if self.padding:
        x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
    f = self.filter.clone()
    out = torch.nn.functional.conv1d(x, f.expand(C, -1, -1), stride=self.stride, groups=C)
    return out


UpSample1d.forward = _upsample_forward_patched
LowPassFilter1d.forward = _lowpass_forward_patched


def snr_db(x, y):
    """
    计算信噪比（dB）。x 为参考，y 为重构。
    """
    noise = x - y
    power_signal = torch.mean(x ** 2, dim=[1, 2])
    power_noise = torch.mean(noise ** 2, dim=[1, 2]) + 1e-8
    snr = 10 * torch.log10(power_signal / power_noise)
    return snr


def evaluate_dataset(
    loader,
    encoder,
    decoder,
    decomp_model,
    wm_encoder,
    wm_decoder,
    device,
    max_payload_bits=64,
    len_token_bits=8,
    min_payload_bits=8,
    wm_strength=0.1,
    save_dir=None,
    num_save=0,
    sample_rate=16000,
):
    total_bits = 0.0
    correct_bits = 0.0
    snr_list = []
    l1_list = []
    saved = 0

    for wav in tqdm(loader, desc="Evaluating"):
        wav = wav.to(device)  # (B, 1, T)
        B = wav.shape[0]

        with torch.no_grad():
            # 提取原始特征
            enc_out = encoder(wav)
            _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)

            # 采样 payload
            bits, mask, _ = sample_payload_batch(
                batch_size=B,
                max_payload_bits=max_payload_bits,
                len_token_bits=len_token_bits,
                min_payload_bits=min_payload_bits,
                device=device,
            )

            # 先得到两种“无水印”重构：
            # 1) 仅 FACodec（不经过分解）的纯重构：用于检查 finetuned decoder / codec 本身音质
            out_dict_codec = decoder(
                enc_out,
                eval_vq=False,
                vq=False,
                quantized=quantized_buf,
                speaker_embedding=spk_emb_orig,
            )
            recon_wav_codec = out_dict_codec["audio"]

            # 2) 经过分解模型但不加水印的重构：用于与加水印版本做 A/B 对比
            recon_vec_clean, _ = decomp_model(spk_emb_orig)
            out_dict_clean = decoder(
                enc_out,
                eval_vq=False,
                vq=False,
                quantized=quantized_buf,
                speaker_embedding=recon_vec_clean,
            )
            recon_wav_clean = out_dict_clean["audio"]

            # 嵌入：FiLM 调制分解特征 -> 生成带水印版本
            wm_out = wm_encoder(bits, mask)
            spk_emb_mod = apply_film(spk_emb_orig, wm_out["gamma"], wm_out["beta"], strength=wm_strength)
            recon_vec, _ = decomp_model(spk_emb_mod)

            out_dict = decoder(
                enc_out,
                eval_vq=False,
                vq=False,
                quantized=quantized_buf,
                speaker_embedding=recon_vec,
            )
            wm_wav = out_dict["audio"]

            # 对齐长度（裁剪或填充）
            orig_len = wav.shape[-1]
            gen_len = wm_wav.shape[-1]
            if gen_len > orig_len:
                wm_wav = wm_wav[..., :orig_len]
            elif gen_len < orig_len:
                pad_len = orig_len - gen_len
                wm_wav = torch.nn.functional.pad(wm_wav, (0, pad_len))

            # 对齐 clean 重构版本长度
            gen_len_clean = recon_wav_clean.shape[-1]
            if gen_len_clean > orig_len:
                recon_wav_clean = recon_wav_clean[..., :orig_len]
            elif gen_len_clean < orig_len:
                pad_len_clean = orig_len - gen_len_clean
                recon_wav_clean = torch.nn.functional.pad(recon_wav_clean, (0, pad_len_clean))

            # 对齐 codec-only 重构版本长度
            gen_len_codec = recon_wav_codec.shape[-1]
            if gen_len_codec > orig_len:
                recon_wav_codec = recon_wav_codec[..., :orig_len]
            elif gen_len_codec < orig_len:
                pad_len_codec = orig_len - gen_len_codec
                recon_wav_codec = torch.nn.functional.pad(recon_wav_codec, (0, pad_len_codec))

            # 保存音频样本（随机抽取）
            if save_dir and saved < num_save:
                os.makedirs(save_dir, exist_ok=True)
                for i in range(B):
                    if saved >= num_save:
                        break
                    if num_save < len(loader.dataset):
                        keep = random.random() < (num_save / max(1, len(loader.dataset)))
                    else:
                        keep = True
                    if not keep:
                        continue
                    sf.write(
                        os.path.join(save_dir, f"sample_{saved}_clean.wav"),
                        wav[i, 0].cpu().numpy(),
                        sample_rate,
                    )
                    sf.write(
                        os.path.join(save_dir, f"sample_{saved}_codec_only.wav"),
                        recon_wav_codec[i, 0].cpu().numpy(),
                        sample_rate,
                    )
                    sf.write(
                        os.path.join(save_dir, f"sample_{saved}_recon_nwm.wav"),
                        recon_wav_clean[i, 0].cpu().numpy(),
                        sample_rate,
                    )
                    sf.write(
                        os.path.join(save_dir, f"sample_{saved}_watermarked.wav"),
                        wm_wav[i, 0].cpu().numpy(),
                        sample_rate,
                    )
                    saved += 1

            # 重新编码以提取水印
            enc_out_wm = encoder(wm_wav)
            _, _, _, _, spk_emb_rec = decoder(enc_out_wm, eval_vq=False, vq=True)
            _, o_matrix_rec = decomp_model(spk_emb_rec)
            wm_logits = wm_decoder(o_matrix_rec, decomp_model.tokens, spk_emb_rec)

            correct_bits += masked_bit_accuracy(wm_logits, bits, mask) * mask.sum().item()
            total_bits += mask.sum().item()

            # 音质指标
            snr_batch = snr_db(wav, wm_wav).cpu()
            l1_batch = torch.mean(torch.abs(wav - wm_wav), dim=[1, 2]).cpu()
            snr_list.append(snr_batch)
            l1_list.append(l1_batch)

    bit_acc = correct_bits / max(total_bits, 1e-6)

    snr_all = torch.cat(snr_list) if snr_list else torch.tensor([])
    l1_all = torch.cat(l1_list) if l1_list else torch.tensor([])

    metrics = {
        "bit_acc": bit_acc,
        "snr_mean": snr_all.mean().item() if snr_all.numel() > 0 else float("nan"),
        "snr_std": snr_all.std().item() if snr_all.numel() > 0 else float("nan"),
        "l1_mean": l1_all.mean().item() if l1_all.numel() > 0 else float("nan"),
        "l1_std": l1_all.std().item() if l1_all.numel() > 0 else float("nan"),
        "num_samples": len(loader.dataset),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Validate watermark accuracy and audio quality")
    parser.add_argument(
        "--ckpt_decoder",
        type=str,
        # 与 train_finetune.py 中保存的一致：优先加载 best_acc 模型
        default=os.path.join(ROOT, "ckpts", "decoder_best_acc_16+spk.pth"),
        help="Path to finetuned decoder checkpoint (default: best_acc)",
    )
    parser.add_argument(
        "--ckpt_decomp",
        type=str,
        default=None,
        help="Path to decomposition checkpoint (default: best, fallback latest)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size per device",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of dataloader workers",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="/home/yanjunzhe/project/WM_V1/subspace_wm/sanity_16bit_spk_audios",
        help="Directory to save sample audios (clean + watermarked)",
    )
    parser.add_argument(
        "--num_save",
        type=int,
        default=10,
        help="Number of samples to save per dataset",
    )
    parser.add_argument(
        "--max_payload_bits",
        type=int,
        # 需与 train_finetune.py 中训练配置保持一致（默认 8bit）
        default=16,
        help="最大 payload 长度（比特），需与训练时一致",
    )
    parser.add_argument(
        "--len_token_bits",
        type=int,
        default=8,
        help="长度编码使用的比特数（训练时为 8）",
    )
    parser.add_argument(
        "--min_payload_bits",
        type=int,
        default=16,
        help="最小 payload 长度（比特），训练时为 8",
    )
    parser.add_argument(
        "--wm_strength",
        type=float,
        default=0.08,
        help="FiLM 调制强度（需与训练时一致，默认 0.06）",
    )
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载模型
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    WM_CKPT = args.ckpt_decoder  # 训练好的 ckpt（包含 decoder + wm_encoder + wm_decoder）

    if not os.path.exists(ENC_CKPT):
        raise FileNotFoundError(f"FACodec encoder not found: {ENC_CKPT}")
    if not os.path.exists(WM_CKPT):
        raise FileNotFoundError(f"Watermark checkpoint not found: {WM_CKPT}")

    # 分解模型 ckpt 选择
    if args.ckpt_decomp:
        DECOMP_CKPT = args.ckpt_decomp
    else:
        DECOMP_CKPT = os.path.join(ROOT, "ckpts", "decomposition_basis_best.pth")
        if not os.path.exists(DECOMP_CKPT):
            DECOMP_CKPT = os.path.join(ROOT, "ckpts", "decomposition_basis_latest.pth")
    if not os.path.exists(DECOMP_CKPT):
        raise FileNotFoundError(f"Decomposition checkpoint not found: {DECOMP_CKPT}")

    print("Loading models...")
    # 1. FACodec Encoder（始终从官方二进制加载）
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    encoder.load_state_dict(torch.load(ENC_CKPT, map_location=device))
    encoder.to(device).eval()

    # 2. 初始化 Decoder 和 Watermark 模块结构
    decoder = FACodecDecoder(
        in_channels=256,
        upsample_initial_channel=1024,
        ngf=32,
        up_ratios=[5, 5, 4, 2],
        vq_num_q_c=2,
        vq_num_q_p=1,
        vq_num_q_r=3,
        vq_dim=256,
        codebook_dim=8,
        codebook_size_prosody=10,
        codebook_size_content=10,
        codebook_size_residual=10,
        use_gr_x_timbre=True,
        use_gr_residual_f0=True,
        use_gr_residual_phone=True,
    )
    wm_encoder = WatermarkEncoder(
        feature_dim=256,
        hidden_dim=256,
        max_payload_bits=args.max_payload_bits,
        len_token_bits=args.len_token_bits,
    )
    wm_decoder = WatermarkDecoder(
        max_payload_bits=args.max_payload_bits,
        len_token_bits=args.len_token_bits,
        token_dim=32,
        num_heads=8,
        speaker_dim=256,
        hidden_dim=256,
    )

    # 3. 从训练好的 ckpt 加载权重（与 train_finetune.py 保存格式一致）
    print(f"Loading checkpoint from: {WM_CKPT}")
    ckpt_obj = torch.load(WM_CKPT, map_location=device)
    if isinstance(ckpt_obj, dict) and "decoder" in ckpt_obj:
        decoder.load_state_dict(ckpt_obj["decoder"])
        if "wm_encoder" in ckpt_obj:
            wm_encoder.load_state_dict(ckpt_obj["wm_encoder"], strict=True)
            print("✓ Loaded wm_encoder from checkpoint")
        else:
            raise ValueError(f"Checkpoint {WM_CKPT} missing 'wm_encoder' key")
        if "wm_decoder" in ckpt_obj:
            wm_decoder.load_state_dict(ckpt_obj["wm_decoder"], strict=True)
            print("✓ Loaded wm_decoder from checkpoint")
        else:
            raise ValueError(f"Checkpoint {WM_CKPT} missing 'wm_decoder' key")
        print("✓ Loaded decoder from checkpoint (frozen FACodec weights)")
    else:
        raise ValueError(
            f"Checkpoint {WM_CKPT} format error: expected dict with 'decoder', 'wm_encoder', 'wm_decoder' keys"
        )

    decoder.to(device).eval()
    wm_encoder.to(device).eval()
    wm_decoder.to(device).eval()

    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()

    datasets = [
        ("/home/yanjunzhe/data/csvs/vctk_val.csv", "vctk_val"),
        ("/home/yanjunzhe/data/csvs/test_clean.csv", "test_clean"),
    ]

    for csv_path, name in datasets:
        if not os.path.exists(csv_path):
            print(f"[Warn] dataset not found: {csv_path}, skip")
            continue
        print(f"\n--- Evaluating dataset: {name} ({csv_path}) ---")
        ds = AudioDataset([csv_path], sample_rate=16000, max_len=32000)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        metrics = evaluate_dataset(
            loader=loader,
            encoder=encoder,
            decoder=decoder,
            decomp_model=decomp_model,
            wm_encoder=wm_encoder,
            wm_decoder=wm_decoder,
            device=device,
            max_payload_bits=args.max_payload_bits,
            len_token_bits=args.len_token_bits,
            min_payload_bits=args.min_payload_bits,
            wm_strength=args.wm_strength,
            save_dir=os.path.join(args.save_dir, name) if args.save_dir else None,
            num_save=args.num_save,
        )

        print(f"Samples: {metrics['num_samples']}")
        print(f"Bit Acc: {metrics['bit_acc']*100:.2f}%")
        print(f"SNR   : {metrics['snr_mean']:.2f} dB (std {metrics['snr_std']:.2f})")
        print(f"L1    : {metrics['l1_mean']:.6f} (std {metrics['l1_std']:.6f})")


if __name__ == "__main__":
    main()

