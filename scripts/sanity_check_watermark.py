import os
import sys
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

FACODEC_ROOT = os.path.join(ROOT, "facodec", "naturalspeech3_facodec")
if FACODEC_ROOT not in sys.path:
    sys.path.append(FACODEC_ROOT)

from ns3_codec import FACodecEncoder, FACodecDecoder  # noqa: E402
from modules.decomposition import MatrixDecomposition  # noqa: E402
from utils.dataset import AudioDataset  # noqa: E402
from utils.losses import reconstruction_loss  # noqa: E402
from models import WatermarkEncoder, WatermarkDecoder, apply_film  # noqa: E402
from utils.wm import sample_payload_batch, masked_bce_loss, masked_bit_accuracy  # noqa: E402


def build_models(device, args):
    # Encoder
    enc_ckpt = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    encoder.load_state_dict(torch.load(enc_ckpt, map_location=device))
    encoder.to(device).eval()

    # Decomposition
    decomp_ckpt = args.ckpt_decomp
    if decomp_ckpt is None:
        decomp_ckpt = os.path.join(ROOT, "ckpts", "decomposition_basis_best.pth")
        if not os.path.exists(decomp_ckpt):
            decomp_ckpt = os.path.join(ROOT, "ckpts", "decomposition_basis_latest.pth")
    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(decomp_ckpt, map_location=device))
    decomp_model.to(device).eval()

    # Decoder + watermark modules
    dec_ckpt = args.ckpt_decoder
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

    ckpt_obj = torch.load(dec_ckpt, map_location=device)
    if isinstance(ckpt_obj, dict) and "decoder" in ckpt_obj:
        decoder.load_state_dict(ckpt_obj["decoder"])
        if "wm_encoder" in ckpt_obj:
            wm_encoder.load_state_dict(ckpt_obj["wm_encoder"], strict=False)
        if "wm_decoder" in ckpt_obj:
            wm_decoder.load_state_dict(ckpt_obj["wm_decoder"], strict=False)
    else:
        decoder.load_state_dict(ckpt_obj)

    # 冻结 FACodec 解码器权重，只训练水印相关模块，避免破坏原始 codec 音质
    decoder.to(device).eval()
    for p in decoder.parameters():
        p.requires_grad = False

    wm_encoder.to(device)
    wm_decoder.to(device)

    return encoder, decoder, decomp_model, wm_encoder, wm_decoder


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Small-batch overfit sanity check for watermark pipeline")
    # 默认直接加载 FACodec 官方 decoder 权重进行过拟合测试
    parser.add_argument(
        "--ckpt_decoder",
        type=str,
        default=os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin"),
        help="Path to decoder checkpoint (default: FACodec official decoder)",
    )
    parser.add_argument("--ckpt_decomp", type=str, default=None)
    parser.add_argument("--train_csv", type=str, default="/home/yanjunzhe/data/csvs/vctk_train.csv")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lambda_wm", type=float, default=10.0)
    parser.add_argument("--wm_strength", type=float, default=0.1)
    parser.add_argument("--max_payload_bits", type=int, default=8)
    parser.add_argument("--len_token_bits", type=int, default=8)
    parser.add_argument("--min_payload_bits", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=32000)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save fixed-batch clean / recon / watermarked audios after training",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Sample rate for saved audio",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    encoder, decoder, decomp_model, wm_encoder, wm_decoder = build_models(device, args)

    # 小 batch 过拟合阶段也只训练水印编码/解码器，不调整 FACodec decoder
    optimizer = torch.optim.AdamW(
        list(wm_encoder.parameters()) + list(wm_decoder.parameters()),
        lr=args.lr,
    )

    # 构建数据集，只取一个固定 batch 做过拟合
    ds = AudioDataset([args.train_csv], sample_rate=16000, max_len=args.max_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    data_iter = iter(loader)
    wav_fixed = next(data_iter).to(device)  # 固定一批 wav
    B = wav_fixed.shape[0]

    # 固定一组 payload bits
    bits_fixed, mask_fixed, _ = sample_payload_batch(
        batch_size=B,
        max_payload_bits=args.max_payload_bits,
        len_token_bits=args.len_token_bits,
        min_payload_bits=args.min_payload_bits,
        device=device,
    )

    wm_encoder.train()
    wm_decoder.train()

    for step in range(1, args.steps + 1):
        wav = wav_fixed
        bits = bits_fixed
        mask = mask_fixed

        with torch.no_grad():
            enc_out = encoder(wav)
            _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)

        wm_out = wm_encoder(bits, mask)
        spk_emb_mod = apply_film(spk_emb_orig, wm_out["gamma"], wm_out["beta"], strength=args.wm_strength)
        recon_vec, o_matrix = decomp_model(spk_emb_mod)

        out_dict = decoder(enc_out, eval_vq=False, vq=False, quantized=quantized_buf, speaker_embedding=recon_vec)
        recon_wav = out_dict["audio"]

        enc_out_att = encoder(recon_wav)
        _, _, _, _, spk_emb_rec = decoder(enc_out_att, eval_vq=False, vq=True)
        _, o_matrix_rec = decomp_model(spk_emb_rec)

        wm_logits = wm_decoder(o_matrix_rec, decomp_model.tokens, spk_emb_rec)

        loss_wm = masked_bce_loss(wm_logits, bits, mask)
        loss_rec = reconstruction_loss(recon_wav, wav)
        acc = masked_bit_accuracy(wm_logits, bits, mask)

        loss = loss_rec + args.lambda_wm * loss_wm
        optimizer.zero_grad()
        loss.backward()

        trainable_params = list(wm_encoder.parameters()) + list(wm_decoder.parameters())
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        if step % 5 == 0 or step == 1 or step == args.steps:
            logging.info(
                f"Step {step}/{args.steps} | "
                f"Rec {loss_rec.item():.4f} | WM {loss_wm.item():.4f} | "
                f"BitAcc {acc:.4f} | Total {loss.item():.4f}"
            )

    # 训练结束后，用当前参数在固定 batch 上推一次，并导出音频
    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)
        logging.info(f"Saving fixed-batch audios to {args.save_dir}")

        with torch.no_grad():
            enc_out = encoder(wav_fixed)
            _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)

            # 无水印、仅分解-重构
            recon_vec_clean, _ = decomp_model(spk_emb_orig)
            out_dict_clean = decoder(
                enc_out,
                eval_vq=False,
                vq=False,
                quantized=quantized_buf,
                speaker_embedding=recon_vec_clean,
            )
            recon_wav_clean = out_dict_clean["audio"]

            # 加水印后的版本
            wm_out = wm_encoder(bits_fixed, mask_fixed)
            spk_emb_mod = apply_film(
                spk_emb_orig,
                wm_out["gamma"],
                wm_out["beta"],
                strength=args.wm_strength,
            )
            recon_vec_wm, _ = decomp_model(spk_emb_mod)
            out_dict_wm = decoder(
                enc_out,
                eval_vq=False,
                vq=False,
                quantized=quantized_buf,
                speaker_embedding=recon_vec_wm,
            )
            recon_wav_wm = out_dict_wm["audio"]

            # 对齐长度，并逐条保存
            orig_len = wav_fixed.shape[-1]
            for i in range(B):
                clean_i = wav_fixed[i, 0]
                nwm_i = recon_wav_clean[i, 0]
                wm_i = recon_wav_wm[i, 0]

                def _align(x):
                    x_len = x.shape[-1]
                    if x_len > orig_len:
                        return x[..., :orig_len]
                    if x_len < orig_len:
                        pad_len = orig_len - x_len
                        return F.pad(x, (0, pad_len))
                    return x

                clean_i = _align(clean_i).cpu().numpy()
                nwm_i = _align(nwm_i).cpu().numpy()
                wm_i = _align(wm_i).cpu().numpy()

                sf.write(os.path.join(args.save_dir, f"sample_{i}_clean.wav"), clean_i, args.sample_rate)
                sf.write(os.path.join(args.save_dir, f"sample_{i}_recon_nwm.wav"), nwm_i, args.sample_rate)
                sf.write(os.path.join(args.save_dir, f"sample_{i}_watermarked.wav"), wm_i, args.sample_rate)


if __name__ == "__main__":
    main()
