import os
import sys

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. 配置
    TEST_CSV = "/home/yanjunzhe/data/csvs/test_clean.csv"
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_best.pth")
    
    if not os.path.exists(DECOMP_CKPT):
        print(f"Warning: {DECOMP_CKPT} not found, trying latest...")
        DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_latest.pth")
        if not os.path.exists(DECOMP_CKPT):
            raise FileNotFoundError(f"Decomposition checkpoint not found in {CKPT_DIR}")
    
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    
    if not os.path.exists(ENC_CKPT):
        raise FileNotFoundError(f"FACodec encoder not found: {ENC_CKPT}")
    if not os.path.exists(DEC_CKPT):
        raise FileNotFoundError(f"FACodec decoder not found: {DEC_CKPT}")
    
    # 2. 加载模型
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
    
    # 加载分解模型
    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()
    print(f"Loaded decomposition model from: {DECOMP_CKPT}")
    
    # 3. 准备测试数据
    print(f"Loading test dataset from: {TEST_CSV}")
    test_dataset = AudioDataset([TEST_CSV], sample_rate=16000, max_len=32000)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )
    print(f"Test samples: {len(test_dataset)}")
    
    # 4. 测试指标
    all_mse_losses = []
    all_cosine_sims = []
    all_o_matrix_stats = []
    
    print("\n" + "="*60)
    print("Testing Decomposition Model...")
    print("="*60)
    
    with torch.no_grad():
        for batch_idx, wav in enumerate(tqdm(test_loader, desc="Testing")):
            wav = wav.to(device)  # (B, 1, T)
            
            # 提取原始 spk_emb
            enc_out = encoder(wav)  # (B, 256, T')
            vq_post_emb, vq_id, _, quantized, spk_embs = decoder(
                enc_out, eval_vq=False, vq=True
            )
            # spk_embs shape: (B, 256)
            
            # 分解与重构
            spk_emb_recon, o_matrix = decomp_model(spk_embs)
            
            # 计算重构误差 (MSE)
            mse_loss = torch.nn.functional.mse_loss(spk_emb_recon, spk_embs, reduction='none')
            mse_per_sample = mse_loss.mean(dim=1).cpu().numpy()
            all_mse_losses.extend(mse_per_sample)
            
            # 计算余弦相似度
            cosine_sim = torch.nn.functional.cosine_similarity(
                spk_emb_recon, spk_embs, dim=1
            ).cpu().numpy()
            all_cosine_sims.extend(cosine_sim)
            
            # 统计 o_matrix 信息（稀疏性、分布等）
            # o_matrix shape: (B, H, N)
            o_sparsity = (o_matrix < 0.01).float().mean().item()  # 接近0的权重比例
            o_max = o_matrix.max(dim=-1)[0].mean().item()  # 每个头最大注意力权重
            o_entropy = -torch.sum(o_matrix * torch.log(o_matrix + 1e-10), dim=-1).mean().item()  # 熵
            
            if batch_idx == 0:
                # 只记录第一批的详细统计
                all_o_matrix_stats = {
                    'sparsity': o_sparsity,
                    'max_attention': o_max,
                    'entropy': o_entropy,
                }
    
    # 5. 统计结果
    all_mse_losses = np.array(all_mse_losses)
    all_cosine_sims = np.array(all_cosine_sims)
    
    print("\n" + "="*60)
    print("Test Results:")
    print("="*60)
    print(f"\n[Reconstruction Error]")
    print(f"  MSE Loss - Mean: {all_mse_losses.mean():.6f}")
    print(f"  MSE Loss - Std:  {all_mse_losses.std():.6f}")
    print(f"  MSE Loss - Min:  {all_mse_losses.min():.6f}")
    print(f"  MSE Loss - Max:  {all_mse_losses.max():.6f}")
    print(f"  MSE Loss - Median: {np.median(all_mse_losses):.6f}")
    
    print(f"\n[Similarity]")
    print(f"  Cosine Similarity - Mean: {all_cosine_sims.mean():.6f}")
    print(f"  Cosine Similarity - Std:  {all_cosine_sims.std():.6f}")
    print(f"  Cosine Similarity - Min:  {all_cosine_sims.min():.6f}")
    print(f"  Cosine Similarity - Max:  {all_cosine_sims.max():.6f}")
    
    print(f"\n[Attention Matrix Statistics]")
    print(f"  Sparsity (<0.01):      {all_o_matrix_stats['sparsity']:.4f}")
    print(f"  Max Attention Weight:  {all_o_matrix_stats['max_attention']:.4f}")
    print(f"  Entropy:               {all_o_matrix_stats['entropy']:.4f}")
    
    # 6. 检查 tokens 的统计信息
    tokens = decomp_model.tokens.detach().cpu()
    print(f"\n[Unified Basis (Tokens) Statistics]")
    print(f"  Shape: {tuple(tokens.shape)}")
    print(f"  Mean:  {tokens.mean().item():.6f}")
    print(f"  Std:   {tokens.std().item():.6f}")
    print(f"  Min:   {tokens.min().item():.6f}")
    print(f"  Max:   {tokens.max().item():.6f}")
    
    print("\n" + "="*60)
    print("Test completed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
