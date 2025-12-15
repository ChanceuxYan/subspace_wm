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
from modules.watermarker import SVDWatermarker  # noqa: E402
from utils.dataset import AudioDataset  # noqa: E402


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
    watermarker,
    device,
    step_size=0.5,
    save_dir=None,
    num_save=0,
    sample_rate=16000,
):
    total_bits = 0
    correct_bits = 0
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

            # 分解并嵌入水印
            _, o_matrix = decomp_model(spk_emb_orig)
            bits = torch.randint(0, 2, (B, 8), device=device).float()
            o_matrix_wm, target_norms = watermarker.embed(o_matrix, bits)
            s_wm = torch.einsum("bhn,hnd->bhd", o_matrix_wm, decomp_model.tokens).reshape(B, -1)

            # 生成带水印音频
            out_dict = decoder(
                enc_out,
                eval_vq=False,
                vq=False,
                quantized=quantized_buf,
                speaker_embedding=s_wm,
            )
            wm_wav = out_dict["audio"]  # (B, 1, T_gen)

            # 对齐长度（裁剪或填充）
            orig_len = wav.shape[-1]
            gen_len = wm_wav.shape[-1]
            if gen_len > orig_len:
                wm_wav = wm_wav[..., :orig_len]
            elif gen_len < orig_len:
                pad_len = orig_len - gen_len
                wm_wav = torch.nn.functional.pad(wm_wav, (0, pad_len))

            # 保存音频样本（随机抽取）
            if save_dir and saved < num_save:
                os.makedirs(save_dir, exist_ok=True)
                for i in range(B):
                    if saved >= num_save:
                        break
                    # 简单抽样：按概率或直接取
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
                        os.path.join(save_dir, f"sample_{saved}_watermarked.wav"),
                        wm_wav[i, 0].cpu().numpy(),
                        sample_rate,
                    )
                    saved += 1

            # 重新编码以提取水印
            enc_out_wm = encoder(wm_wav)
            spk_emb_wm = torch.mean(enc_out_wm, dim=2)
            _, o_matrix_rec = decomp_model(spk_emb_wm)
            pred_norms = torch.norm(o_matrix_rec, p=2, dim=-1)
            extracted_bits = torch.floor(pred_norms / step_size).long() % 2
            bits_int = bits.long()

            correct_bits += (extracted_bits == bits_int).sum().item()
            total_bits += bits.numel()

            # 音质指标
            snr_batch = snr_db(wav, wm_wav).cpu()
            l1_batch = torch.mean(torch.abs(wav - wm_wav), dim=[1, 2]).cpu()
            snr_list.append(snr_batch)
            l1_list.append(l1_batch)

    if total_bits == 0:
        bit_acc = 0.0
    else:
        bit_acc = correct_bits / total_bits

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
        default=os.path.join(ROOT, "ckpts", "finetuned_decoder_epoch10.pth"),
        help="Path to decoder checkpoint",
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
        "--step_size",
        type=float,
        default=0.5,
        help="Watermark step size (must match training/testing)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save sample audios (clean + watermarked)",
    )
    parser.add_argument(
        "--num_save",
        type=int,
        default=10,
        help="Number of samples to save per dataset",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载模型
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = args.ckpt_decoder

    if not os.path.exists(ENC_CKPT):
        raise FileNotFoundError(f"FACodec encoder not found: {ENC_CKPT}")
    if not os.path.exists(DEC_CKPT):
        raise FileNotFoundError(f"Decoder checkpoint not found: {DEC_CKPT}")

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
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    encoder.load_state_dict(torch.load(ENC_CKPT, map_location=device))
    encoder.to(device).eval()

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
    decoder.load_state_dict(torch.load(DEC_CKPT, map_location=device))
    decoder.to(device).eval()

    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()

    watermarker = SVDWatermarker(step_size=args.step_size, device=device)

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
            watermarker=watermarker,
            device=device,
            step_size=args.step_size,
            save_dir=os.path.join(args.save_dir, name) if args.save_dir else None,
            num_save=args.num_save,
        )

        print(f"Samples: {metrics['num_samples']}")
        print(f"Bit Acc: {metrics['bit_acc']*100:.2f}%")
        print(f"SNR   : {metrics['snr_mean']:.2f} dB (std {metrics['snr_std']:.2f})")
        print(f"L1    : {metrics['l1_mean']:.6f} (std {metrics['l1_std']:.6f})")


if __name__ == "__main__":
    main()

