import os
import sys

import torch
from torch.utils.data import DataLoader
import tqdm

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

def run_test(num_trials=1000, test_csv=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Running {num_trials} tests on {device}...")
    print("Using REAL speaker embeddings from FACodec!")

    # 1. 配置路径
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_best.pth")
    if not os.path.exists(DECOMP_CKPT):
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
    
    decomp = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp.to(device).eval()
    print(f"Loaded decomposition model from: {DECOMP_CKPT}")
    
    watermarker = SVDWatermarker(step_size=0.5, device=device)
    
    # 3. 准备真实数据
    if test_csv is None:
        test_csv = "/home/yanjunzhe/data/csvs/test_clean.csv"
    
    print(f"Loading test data from: {test_csv}")
    test_dataset = AudioDataset([test_csv], sample_rate=16000, max_len=32000)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # 每次处理一个样本
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    print(f"Test samples available: {len(test_dataset)}")
    
    success_count = 0
    failures = []
    trial_count = 0
    
    # 4. 循环测试（使用真实的 spk_emb）
    print("\nTesting watermark embedding/extraction with real speaker embeddings...")
    for wav in tqdm.tqdm(test_loader, desc="Processing"):
        if trial_count >= num_trials:
            break
        
        wav = wav.to(device)  # (1, 1, T)
        
        # A. 从真实音频提取 spk_emb
        with torch.no_grad():
            enc_out = encoder(wav)  # (1, 256, T')
            _, _, _, _, spk_emb = decoder(enc_out, eval_vq=False, vq=True)
            # spk_emb shape: (1, 256)
        
        # B. 分解
        with torch.no_grad():
            _, o_matrix = decomp(spk_emb)
        
        # C. 随机生成水印
        target_bits = torch.randint(0, 2, (1, 8)).to(device).float()
        
        # D. 嵌入
        o_wm, _ = watermarker.embed(o_matrix, target_bits)
        
        # E. 提取
        extracted_bits, _ = watermarker.extract(o_wm)
        
        # F. 验证
        target_bits_int = target_bits.long()
        if torch.all(target_bits_int == extracted_bits):
            success_count += 1
        else:
            failures.append({
                "index": trial_count,
                "target": target_bits_int.cpu().numpy(),
                "extracted": extracted_bits.cpu().numpy()
            })
        
        trial_count += 1
    
    # 如果数据不够，用随机 spk_emb 补充
    if trial_count < num_trials:
        print(f"\nNote: Only {trial_count} real samples available, supplementing with random embeddings...")
        for i in range(trial_count, num_trials):
            # 使用随机 spk_emb
            spk_emb = torch.randn(1, 256).to(device)
            
            with torch.no_grad():
                _, o_matrix = decomp(spk_emb)
            
            target_bits = torch.randint(0, 2, (1, 8)).to(device).float()
            o_wm, _ = watermarker.embed(o_matrix, target_bits)
            extracted_bits, _ = watermarker.extract(o_wm)
            
            target_bits_int = target_bits.long()
            if torch.all(target_bits_int == extracted_bits):
                success_count += 1
            else:
                failures.append({
                    "index": i,
                    "target": target_bits_int.cpu().numpy(),
                    "extracted": extracted_bits.cpu().numpy()
                })

    # 5. 结果汇总
    print("\n" + "="*70)
    print("Watermark Embedding/Extraction Test Results:")
    print("="*70)
    print(f"Total Trials:     {num_trials}")
    print(f"Success:          {success_count}")
    print(f"Failures:         {len(failures)}")
    print(f"Success Rate:     {success_count/num_trials*100:.2f}%")
    print("="*70)

    if len(failures) > 0:
        print("\nFirst 10 Failures details:")
        for f in failures[:10]:
            print(f"Trial {f['index']}:")
            print(f"  Target:    {f['target']}")
            print(f"  Extracted: {f['extracted']}")
            print(f"  Match:     {f['target'] == f['extracted']}")
        
        # 统计每个 head 的错误率
        if len(failures) > 0:
            print("\nError Analysis by Head:")
            head_errors = [0] * 8
            for f in failures:
                diff = f['target'] != f['extracted']
                for h in range(8):
                    if diff[h]:
                        head_errors[h] += 1
            for h in range(8):
                error_rate = head_errors[h] / len(failures) * 100
                print(f"  Head {h}: {head_errors[h]} errors ({error_rate:.1f}% of failures)")
        
        print("\n❌ 验证失败！存在不一致的情况。请检查 watermarker.py 的实现。")
    else:
        print("\n✅ 完美通过！所有测试用例的水印嵌入和提取均一致。")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_trials", type=int, default=1000, help="Number of test trials")
    parser.add_argument("--test_csv", type=str, default=None, help="Path to test CSV file")
    args = parser.parse_args()
    
    run_test(num_trials=args.num_trials, test_csv=args.test_csv)