import os
import sys

import torch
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

from ns3_codec import FACodecEncoder, FACodecDecoder # noqa: E402
from modules.decomposition import MatrixDecomposition  # noqa: E402
from utils.dataset import AudioDataset  # noqa: E402

def main():
    # 可选：通过环境变量 CPU_SET 限制当前进程 CPU 亲和性，格式例如 "0,1,2" 或 "0-3"
    cpu_env = os.environ.get("CPU_SET")
    if cpu_env:
        try:
            cpu_list = []
            for part in cpu_env.split(","):
                part = part.strip()
                if "-" in part:
                    start, end = part.split("-", 1)
                    cpu_list.extend(range(int(start), int(end) + 1))
                else:
                    cpu_list.append(int(part))
            os.sched_setaffinity(0, set(cpu_list))
            print(f"[CPU] Affinity set to: {sorted(set(cpu_list))}")
        except Exception as e:
            print(f"[CPU] Failed to set affinity from CPU_SET='{cpu_env}': {e}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 1. 配置
    TRAIN_CSVS = [
        "/home/yanjunzhe/data/csvs/train_clean_360.csv",
        "/home/yanjunzhe/data/csvs/vctk_train.csv",
    ]
    VAL_CSVS = [
        "/home/yanjunzhe/data/csvs/dev_clean.csv",
        "/home/yanjunzhe/data/csvs/vctk_val.csv",
    ]
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    os.makedirs(CKPT_DIR, exist_ok=True)
    print("Loading FACodec Encoder...")
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    if not os.path.exists(ENC_CKPT):
        raise FileNotFoundError(f"FACodec ckpt not found: {ENC_CKPT}")
    print("Loading FACodec Decoder...")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    if not os.path.exists(DEC_CKPT):
        raise FileNotFoundError(f"FACodec ckpt not found: {DEC_CKPT}")
    # 2. 模型加载
    # 加载预训练 FACodec Encoder
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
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
    encoder.load_state_dict(torch.load(ENC_CKPT, map_location=device))
    encoder.to(device).eval()
    decoder.load_state_dict(torch.load(DEC_CKPT, map_location=device))
    decoder.to(device).eval()
    
    # 初始化 Decomposition Model
    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.to(device)
    
    # 3. 优化器
    optimizer = torch.optim.Adam(decomp_model.parameters(), lr=1e-3)
    
    # 4. 数据
    NUM_WORKERS = min(8, os.cpu_count() or 4)
    train_dataset = AudioDataset(TRAIN_CSVS, sample_rate=16000, max_len=32000)
    val_dataset = AudioDataset(VAL_CSVS, sample_rate=16000, max_len=32000)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    
    # 5. 训练循环
    epochs = 500
    print("Start Training Decomposition Basis...")
    best_val = float("inf")
    best_path = os.path.join(CKPT_DIR, "decomposition_basis_best.pth")
    latest_path = os.path.join(CKPT_DIR, "decomposition_basis_latest.pth")
    
    for epoch in range(epochs):
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        total_loss = 0.0
        
        for wav in loop:
            wav = wav.to(device) # (B, 1, T)
            
            with torch.no_grad():
                # 提取 FACodec 音色向量
                enc_out = encoder(wav) # (B, 256, T')

                vq_post_emb, vq_id, _, quantized, spk_embs = decoder(enc_out, eval_vq=False, vq=True)
            
            # 前向
            spk_emb_recon, _ = decomp_model(spk_embs)
            
            # Loss
            loss = torch.nn.functional.mse_loss(spk_emb_recon, spk_embs)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        avg_train = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch+1} Train Avg Loss: {avg_train:.6f}")

        # 验证
        decomp_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for wav in val_loader:
                wav = wav.to(device)
                enc_out = encoder(wav)
                vq_post_emb, vq_id, _, quantized, spk_embs = decoder(enc_out, eval_vq=False, vq=True)
                spk_emb_recon, _ = decomp_model(spk_embs)
                loss = torch.nn.functional.mse_loss(spk_emb_recon, spk_embs)
                val_loss += loss.item()
        avg_val = val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch+1} Val Avg Loss: {avg_val:.6f}")
        decomp_model.train()
        
        # 保存 latest 每轮
        torch.save(decomp_model.state_dict(), latest_path)
        # 保存 best
        if avg_val < best_val:
            best_val = avg_val
            torch.save(decomp_model.state_dict(), best_path)
            print(f"[CKPT] New best ({best_val:.6f}) saved to {best_path}")
        else:
            print(f"[CKPT] Latest saved to {latest_path}")

if __name__ == "__main__":
    main()