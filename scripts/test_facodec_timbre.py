import os
import sys

import torch
import numpy as np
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


def main():
    device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. 配置
    TEST_CSV = "/home/yanjunzhe/data/csvs/test_clean.csv"
    OUTPUT_DIR = os.path.join(ROOT, "output", "facodec_test")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_best.pth")
    
    if not os.path.exists(ENC_CKPT):
        raise FileNotFoundError(f"FACodec encoder not found: {ENC_CKPT}")
    if not os.path.exists(DEC_CKPT):
        raise FileNotFoundError(f"FACodec decoder not found: {DEC_CKPT}")
    if not os.path.exists(DECOMP_CKPT):
        print(f"Warning: {DECOMP_CKPT} not found, trying latest...")
        DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_latest.pth")
        if not os.path.exists(DECOMP_CKPT):
            raise FileNotFoundError(f"Decomposition checkpoint not found in {CKPT_DIR}")
    
    # 2. 加载模型
    print("Loading FACodec models...")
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
    
    # 加载分解模型
    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()
    print(f"Models loaded successfully! (Decomposition model from: {DECOMP_CKPT})")
    
    # 3. 准备测试数据
    print(f"\nLoading test dataset from: {TEST_CSV}")
    test_dataset = AudioDataset([TEST_CSV], sample_rate=16000, max_len=32000)
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    print(f"Test samples: {len(test_dataset)}")
    
    # 4. 测试指标
    # 原有测试：spk_emb_1 vs spk_emb_2
    all_mse_losses = []
    all_cosine_sims = []
    all_l2_diffs = []
    
    # 新增测试：分解重建流程
    # spk_emb_1 vs spk_emb_1' (分解重建)
    all_mse_1_to_1p = []
    all_cosine_1_to_1p = []
    all_l2_1_to_1p = []
    
    # spk_emb_1' vs spk_emb_2 (分解重建后的音色 vs 重构音频提取的音色)
    all_mse_1p_to_2 = []
    all_cosine_1p_to_2 = []
    all_l2_1p_to_2 = []
    
    # spk_emb_1 vs spk_emb_2 (原始 vs 通过分解重建流程得到的最终音色)
    all_mse_1_to_2_decomp = []
    all_cosine_1_to_2_decomp = []
    all_l2_1_to_2_decomp = []
    
    print("\n" + "="*70)
    print("Testing FACodec Timbre Consistency:")
    print("="*70)
    print("\n[Test 1: Direct FACodec Round-trip]")
    print("  Original Audio -> Encoder -> spk_emb_1")
    print("  Original Audio -> Encoder -> Decoder -> Reconstructed Audio")
    print("  Reconstructed Audio -> Encoder -> spk_emb_2")
    print("  Compare: spk_emb_1 vs spk_emb_2")
    print("\n[Test 2: Decomposition-based Round-trip]")
    print("  Original Audio -> Encoder -> spk_emb_1")
    print("  spk_emb_1 -> Decomposition -> Reconstruct -> spk_emb_1'")
    print("  spk_emb_1' -> Decoder -> Reconstructed Audio")
    print("  Reconstructed Audio -> Encoder -> spk_emb_2")
    print("  Compare: spk_emb_1 vs spk_emb_1' vs spk_emb_2")
    print("="*70 + "\n")
    
    sample_count = 0
    max_samples_to_save = 3  # 保存前几个样本的重构音频用于检查
    
    with torch.no_grad():
        for batch_idx, wav_orig in enumerate(tqdm(test_loader, desc="Testing")):
            wav_orig = wav_orig.to(device)  # (B, 1, T)
            B = wav_orig.shape[0]
            
            # ===== Step 1: 原始音频提取音色 =====
            enc_out_1 = encoder(wav_orig)  # (B, 256, T')
            vq_post_emb_1, vq_id_1, _, quantized_1, spk_emb_1 = decoder(
                enc_out_1, eval_vq=False, vq=True
            )
            # spk_emb_1 shape: (B, 256)
            
            # ===== Step 2: 编码-解码重构音频 =====
            # 使用原始提取的 quantized features 和 spk_emb 重构
            # 注意：decoder 当 vq=False 时需要 quantized 和 speaker_embedding 参数
            recon_dict = decoder(
                enc_out_1,  # 这个参数在 vq=False 时可能不会被使用，但需要传入
                eval_vq=False,
                vq=False,
                quantized=quantized_1,
                speaker_embedding=spk_emb_1
            )
            wav_recon = recon_dict["audio"]  # (B, 1, T'')
            
            # 处理长度不匹配（如果重构音频长度与原始不同，进行裁剪或填充）
            orig_len = wav_orig.shape[-1]
            recon_len = wav_recon.shape[-1]
            if recon_len > orig_len:
                wav_recon = wav_recon[..., :orig_len]
            elif recon_len < orig_len:
                pad_len = orig_len - recon_len
                wav_recon = torch.nn.functional.pad(wav_recon, (0, pad_len))
            
            # 保存前几个重构样本用于检查
            if sample_count < max_samples_to_save:
                for i in range(min(B, max_samples_to_save - sample_count)):
                    idx = sample_count + i
                    orig_path = os.path.join(OUTPUT_DIR, f"sample_{idx}_original.wav")
                    recon_path = os.path.join(OUTPUT_DIR, f"sample_{idx}_reconstructed.wav")
                    sf.write(orig_path, wav_orig[i, 0].cpu().numpy(), 16000)
                    sf.write(recon_path, wav_recon[i, 0].cpu().numpy(), 16000)
                sample_count += B
            
            # ===== Step 3: 重构音频再次提取音色 =====
            enc_out_2 = encoder(wav_recon)  # (B, 256, T')
            vq_post_emb_2, vq_id_2, _, quantized_2, spk_emb_2 = decoder(
                enc_out_2, eval_vq=False, vq=True
            )
            # spk_emb_2 shape: (B, 256)
            
            # ===== Step 4: 计算音色一致性指标 =====
            # MSE Loss
            mse_loss = torch.nn.functional.mse_loss(
                spk_emb_1, spk_emb_2, reduction='none'
            )
            mse_per_sample = mse_loss.mean(dim=1).cpu().numpy()
            all_mse_losses.extend(mse_per_sample)
            
            # Cosine Similarity
            cosine_sim = torch.nn.functional.cosine_similarity(
                spk_emb_1, spk_emb_2, dim=1
            ).cpu().numpy()
            all_cosine_sims.extend(cosine_sim)
            
            # L2 Distance
            l2_diff = torch.norm(spk_emb_1 - spk_emb_2, p=2, dim=1).cpu().numpy()
            all_l2_diffs.extend(l2_diff)
            
            # ===== Test 2: 分解重建流程 =====
            # Step 2a: spk_emb_1 -> 分解 -> 重建 -> spk_emb_1'
            spk_emb_1_recon, _ = decomp_model(spk_emb_1)  # (B, 256)
            spk_emb_1p = spk_emb_1_recon  # 重命名为 1'
            
            # 计算 spk_emb_1 vs spk_emb_1'
            mse_1_to_1p = torch.nn.functional.mse_loss(
                spk_emb_1, spk_emb_1p, reduction='none'
            ).mean(dim=1).cpu().numpy()
            all_mse_1_to_1p.extend(mse_1_to_1p)
            
            cosine_1_to_1p = torch.nn.functional.cosine_similarity(
                spk_emb_1, spk_emb_1p, dim=1
            ).cpu().numpy()
            all_cosine_1_to_1p.extend(cosine_1_to_1p)
            
            l2_1_to_1p = torch.norm(spk_emb_1 - spk_emb_1p, p=2, dim=1).cpu().numpy()
            all_l2_1_to_1p.extend(l2_1_to_1p)
            
            # Step 2b: 使用 spk_emb_1' 进行 decoder 重构音频
            recon_dict_decomp = decoder(
                enc_out_1,
                eval_vq=False,
                vq=False,
                quantized=quantized_1,
                speaker_embedding=spk_emb_1p
            )
            wav_recon_decomp = recon_dict_decomp["audio"]  # (B, 1, T'')
            
            # 处理长度
            recon_decomp_len = wav_recon_decomp.shape[-1]
            if recon_decomp_len > orig_len:
                wav_recon_decomp = wav_recon_decomp[..., :orig_len]
            elif recon_decomp_len < orig_len:
                pad_len = orig_len - recon_decomp_len
                wav_recon_decomp = torch.nn.functional.pad(wav_recon_decomp, (0, pad_len))
            
            # Step 2c: 对重构音频再次进行 facodec 编码，得到 spk_emb_2_decomp
            enc_out_2_decomp = encoder(wav_recon_decomp)
            vq_post_emb_2_decomp, vq_id_2_decomp, _, quantized_2_decomp, spk_emb_2_decomp = decoder(
                enc_out_2_decomp, eval_vq=False, vq=True
            )
            
            # 计算 spk_emb_1' vs spk_emb_2_decomp
            mse_1p_to_2 = torch.nn.functional.mse_loss(
                spk_emb_1p, spk_emb_2_decomp, reduction='none'
            ).mean(dim=1).cpu().numpy()
            all_mse_1p_to_2.extend(mse_1p_to_2)
            
            cosine_1p_to_2 = torch.nn.functional.cosine_similarity(
                spk_emb_1p, spk_emb_2_decomp, dim=1
            ).cpu().numpy()
            all_cosine_1p_to_2.extend(cosine_1p_to_2)
            
            l2_1p_to_2 = torch.norm(spk_emb_1p - spk_emb_2_decomp, p=2, dim=1).cpu().numpy()
            all_l2_1p_to_2.extend(l2_1p_to_2)
            
            # 计算 spk_emb_1 vs spk_emb_2_decomp (整体一致性)
            mse_1_to_2_decomp = torch.nn.functional.mse_loss(
                spk_emb_1, spk_emb_2_decomp, reduction='none'
            ).mean(dim=1).cpu().numpy()
            all_mse_1_to_2_decomp.extend(mse_1_to_2_decomp)
            
            cosine_1_to_2_decomp = torch.nn.functional.cosine_similarity(
                spk_emb_1, spk_emb_2_decomp, dim=1
            ).cpu().numpy()
            all_cosine_1_to_2_decomp.extend(cosine_1_to_2_decomp)
            
            l2_1_to_2_decomp = torch.norm(spk_emb_1 - spk_emb_2_decomp, p=2, dim=1).cpu().numpy()
            all_l2_1_to_2_decomp.extend(l2_1_to_2_decomp)
    
    # 5. 统计结果
    all_mse_losses = np.array(all_mse_losses)
    all_cosine_sims = np.array(all_cosine_sims)
    all_l2_diffs = np.array(all_l2_diffs)
    
    # 分解重建流程的统计
    all_mse_1_to_1p = np.array(all_mse_1_to_1p)
    all_cosine_1_to_1p = np.array(all_cosine_1_to_1p)
    all_l2_1_to_1p = np.array(all_l2_1_to_1p)
    
    all_mse_1p_to_2 = np.array(all_mse_1p_to_2)
    all_cosine_1p_to_2 = np.array(all_cosine_1p_to_2)
    all_l2_1p_to_2 = np.array(all_l2_1p_to_2)
    
    all_mse_1_to_2_decomp = np.array(all_mse_1_to_2_decomp)
    all_cosine_1_to_2_decomp = np.array(all_cosine_1_to_2_decomp)
    all_l2_1_to_2_decomp = np.array(all_l2_1_to_2_decomp)
    
    print("\n" + "="*70)
    print("FACodec Timbre Consistency Test Results:")
    print("="*70)
    
    print(f"\n[Test 1: Direct FACodec Round-trip]")
    print(f"  spk_emb_1 vs spk_emb_2 (Original -> Direct Reconstruction)")
    print(f"    MSE Loss - Mean: {all_mse_losses.mean():.6f}, Std: {all_mse_losses.std():.6f}")
    print(f"    Cosine Sim - Mean: {all_cosine_sims.mean():.6f}, Std: {all_cosine_sims.std():.6f}")
    print(f"    L2 Distance - Mean: {all_l2_diffs.mean():.6f}, Std: {all_l2_diffs.std():.6f}")
    
    print(f"\n[Test 2: Decomposition-based Round-trip]")
    print(f"  (a) spk_emb_1 vs spk_emb_1' (Decomposition Reconstruction)")
    print(f"    MSE Loss - Mean: {all_mse_1_to_1p.mean():.6f}, Std: {all_mse_1_to_1p.std():.6f}")
    print(f"    Cosine Sim - Mean: {all_cosine_1_to_1p.mean():.6f}, Std: {all_cosine_1_to_1p.std():.6f}")
    print(f"    L2 Distance - Mean: {all_l2_1_to_1p.mean():.6f}, Std: {all_l2_1_to_1p.std():.6f}")
    
    print(f"\n  (b) spk_emb_1' vs spk_emb_2 (Reconstructed Embedding -> Decoded Audio -> Re-extracted)")
    print(f"    MSE Loss - Mean: {all_mse_1p_to_2.mean():.6f}, Std: {all_mse_1p_to_2.std():.6f}")
    print(f"    Cosine Sim - Mean: {all_cosine_1p_to_2.mean():.6f}, Std: {all_cosine_1p_to_2.std():.6f}")
    print(f"    L2 Distance - Mean: {all_l2_1p_to_2.mean():.6f}, Std: {all_l2_1p_to_2.std():.6f}")
    
    print(f"\n  (c) spk_emb_1 vs spk_emb_2 (Overall Consistency: Original -> Full Decomposition Pipeline)")
    print(f"    MSE Loss - Mean: {all_mse_1_to_2_decomp.mean():.6f}, Std: {all_mse_1_to_2_decomp.std():.6f}")
    print(f"    Cosine Sim - Mean: {all_cosine_1_to_2_decomp.mean():.6f}, Std: {all_cosine_1_to_2_decomp.std():.6f}")
    print(f"    L2 Distance - Mean: {all_l2_1_to_2_decomp.mean():.6f}, Std: {all_l2_1_to_2_decomp.std():.6f}")
    
    # 6. 一致性判断
    print(f"\n[Consistency Analysis - Test 1 (Direct Round-trip)]")
    high_sim = (all_cosine_sims > 0.99).sum()
    medium_sim = ((all_cosine_sims > 0.95) & (all_cosine_sims <= 0.99)).sum()
    low_sim = (all_cosine_sims <= 0.95).sum()
    print(f"  High similarity (>0.99):    {high_sim:5d} ({high_sim/len(all_cosine_sims)*100:5.2f}%)")
    print(f"  Medium similarity (0.95-0.99): {medium_sim:5d} ({medium_sim/len(all_cosine_sims)*100:5.2f}%)")
    print(f"  Low similarity (<0.95):     {low_sim:5d} ({low_sim/len(all_cosine_sims)*100:5.2f}%)")
    
    print(f"\n[Consistency Analysis - Test 2a (Decomposition: spk_emb_1 vs spk_emb_1')]")
    high_1_to_1p = (all_cosine_1_to_1p > 0.99).sum()
    medium_1_to_1p = ((all_cosine_1_to_1p > 0.95) & (all_cosine_1_to_1p <= 0.99)).sum()
    low_1_to_1p = (all_cosine_1_to_1p <= 0.95).sum()
    print(f"  High similarity (>0.99):    {high_1_to_1p:5d} ({high_1_to_1p/len(all_cosine_1_to_1p)*100:5.2f}%)")
    print(f"  Medium similarity (0.95-0.99): {medium_1_to_1p:5d} ({medium_1_to_1p/len(all_cosine_1_to_1p)*100:5.2f}%)")
    print(f"  Low similarity (<0.95):     {low_1_to_1p:5d} ({low_1_to_1p/len(all_cosine_1_to_1p)*100:5.2f}%)")
    
    print(f"\n[Consistency Analysis - Test 2b (Reconstructed Embedding -> Audio -> Re-extracted: spk_emb_1' vs spk_emb_2)]")
    high_1p_to_2 = (all_cosine_1p_to_2 > 0.99).sum()
    medium_1p_to_2 = ((all_cosine_1p_to_2 > 0.95) & (all_cosine_1p_to_2 <= 0.99)).sum()
    low_1p_to_2 = (all_cosine_1p_to_2 <= 0.95).sum()
    print(f"  High similarity (>0.99):    {high_1p_to_2:5d} ({high_1p_to_2/len(all_cosine_1p_to_2)*100:5.2f}%)")
    print(f"  Medium similarity (0.95-0.99): {medium_1p_to_2:5d} ({medium_1p_to_2/len(all_cosine_1p_to_2)*100:5.2f}%)")
    print(f"  Low similarity (<0.95):     {low_1p_to_2:5d} ({low_1p_to_2/len(all_cosine_1p_to_2)*100:5.2f}%)")
    
    print(f"\n[Consistency Analysis - Test 2c (Overall: spk_emb_1 vs spk_emb_2 via decomposition)]")
    high_1_to_2_decomp = (all_cosine_1_to_2_decomp > 0.99).sum()
    medium_1_to_2_decomp = ((all_cosine_1_to_2_decomp > 0.95) & (all_cosine_1_to_2_decomp <= 0.99)).sum()
    low_1_to_2_decomp = (all_cosine_1_to_2_decomp <= 0.95).sum()
    print(f"  High similarity (>0.99):    {high_1_to_2_decomp:5d} ({high_1_to_2_decomp/len(all_cosine_1_to_2_decomp)*100:5.2f}%)")
    print(f"  Medium similarity (0.95-0.99): {medium_1_to_2_decomp:5d} ({medium_1_to_2_decomp/len(all_cosine_1_to_2_decomp)*100:5.2f}%)")
    print(f"  Low similarity (<0.95):     {low_1_to_2_decomp:5d} ({low_1_to_2_decomp/len(all_cosine_1_to_2_decomp)*100:5.2f}%)")
    
    if sample_count > 0:
        print(f"\n[Output Files]")
        print(f"  Saved {min(sample_count, max_samples_to_save)} sample pairs to: {OUTPUT_DIR}")
        print(f"  You can listen to them to verify audio quality.")
    
    print("\n" + "="*70)
    print("Test completed!")
    print("="*70 + "\n")
    
    # 7. 结论
    print("\n" + "="*70)
    print("Summary & Conclusions:")
    print("="*70)
    
    avg_cosine_1 = all_cosine_sims.mean()
    print(f"\n[Test 1: Direct Round-trip]")
    if avg_cosine_1 > 0.99:
        print("  ✓ Excellent timbre consistency! FACodec maintains speaker identity well.")
    elif avg_cosine_1 > 0.95:
        print("  ✓ Good timbre consistency. Minor variations acceptable.")
    elif avg_cosine_1 > 0.90:
        print("  ⚠ Moderate timbre consistency. Some speaker identity loss.")
    else:
        print("  ✗ Poor timbre consistency. Significant speaker identity loss!")
    
    avg_cosine_1_to_1p = all_cosine_1_to_1p.mean()
    print(f"\n[Test 2a: Decomposition Reconstruction]")
    if avg_cosine_1_to_1p > 0.99:
        print("  ✓ Excellent! Decomposition model preserves speaker identity well.")
    elif avg_cosine_1_to_1p > 0.95:
        print("  ✓ Good decomposition quality. Minor reconstruction loss.")
    elif avg_cosine_1_to_1p > 0.90:
        print("  ⚠ Moderate decomposition quality. Some information loss.")
    else:
        print("  ✗ Poor decomposition quality. Significant information loss!")
    
    avg_cosine_1p_to_2 = all_cosine_1p_to_2.mean()
    print(f"\n[Test 2b: Reconstructed Embedding -> Audio -> Re-extracted]")
    if avg_cosine_1p_to_2 > 0.99:
        print("  ✓ Excellent! Reconstructed embedding works well with decoder.")
    elif avg_cosine_1p_to_2 > 0.95:
        print("  ✓ Good compatibility between reconstructed embedding and decoder.")
    elif avg_cosine_1p_to_2 > 0.90:
        print("  ⚠ Moderate compatibility. Some degradation in audio encoding.")
    else:
        print("  ✗ Poor compatibility. Significant degradation in audio encoding.")
    
    avg_cosine_1_to_2_decomp = all_cosine_1_to_2_decomp.mean()
    print(f"\n[Test 2c: Overall Decomposition Pipeline]")
    if avg_cosine_1_to_2_decomp > 0.99:
        print("  ✓ Excellent! Full decomposition pipeline maintains speaker identity.")
    elif avg_cosine_1_to_2_decomp > 0.95:
        print("  ✓ Good overall pipeline performance.")
    elif avg_cosine_1_to_2_decomp > 0.90:
        print("  ⚠ Moderate overall performance. Cumulative errors may affect quality.")
    else:
        print("  ✗ Poor overall performance. Significant cumulative errors.")
    
    print()


if __name__ == "__main__":
    main()
