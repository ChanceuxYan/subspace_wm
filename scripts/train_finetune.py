import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import logging

# --- 路径配置 ---
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

FACODEC_ROOT = os.path.join(ROOT, "facodec", "naturalspeech3_facodec")
if FACODEC_ROOT not in sys.path:
    sys.path.append(FACODEC_ROOT)

# --- 模块导入 ---
from ns3_codec import FACodecEncoder, FACodecDecoder  # noqa: E402
from modules.decomposition import MatrixDecomposition  # noqa: E402
from modules.watermarker import SVDWatermarker  # noqa: E402
from modules.attack import SimulatedAttack  # noqa: E402
from utils.dataset import AudioDataset  # noqa: E402
from utils.losses import reconstruction_loss, robust_watermark_loss  # noqa: E402

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# -----------------------------------------------------------------------------
# DDP 工具
# -----------------------------------------------------------------------------
def setup_distributed(rank, world_size, backend='nccl'):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_distributed():
    dist.destroy_process_group()

# -----------------------------------------------------------------------------
# 训练主逻辑
# -----------------------------------------------------------------------------
def main_worker(rank, world_size, use_ddp=True):
    # 1. 环境初始化
    if use_ddp and world_size > 1:
        setup_distributed(rank, world_size)
        device = torch.device(f'cuda:{rank}')
        is_main_process = (rank == 0)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        is_main_process = True
        rank = 0
        world_size = 1

    # 2. 配置与超参数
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
    
    # 权重路径
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_best.pth") # 你的基底模型
    
    # 训练参数
    EPOCHS = 30
    BATCH_SIZE = 4       # 单卡 Batch Size
    ACCUM_STEPS = 4      # 梯度累积步数 -> 等效 Batch = 4 * 4 * GPUs
    LR = 1e-4
    LAMBDA_WM = 50.0     # 初始高权重，强迫学习水印
    STEP_SIZE = 1.0      # 增大步长，增强抗噪区间
    
    # 3. 模型加载
    if is_main_process:
        logger.info(f"Loading models on {device}...")

    # A. Encoder (冻结)
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    encoder.load_state_dict(torch.load(ENC_CKPT, map_location=device))
    encoder.to(device).eval()

    # B. Decomposition (冻结)
    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()

    # C. Decoder (可训练)
    decoder = FACodecDecoder(
        in_channels=256,
        upsample_initial_channel=1024,
        ngf=32,
        up_ratios=[5, 5, 4, 2],
        vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3, vq_dim=256,
        codebook_dim=8, codebook_size_prosody=10, codebook_size_content=10, codebook_size_residual=10,
        use_gr_x_timbre=True, use_gr_residual_f0=True, use_gr_residual_phone=True,
    )
    decoder.load_state_dict(torch.load(DEC_CKPT, map_location=device))
    decoder.to(device).train()

    if use_ddp and world_size > 1:
        decoder = DDP(decoder, device_ids=[rank], output_device=rank, find_unused_parameters=True)

    # D. 工具组件
    watermarker = SVDWatermarker(step_size=STEP_SIZE, device=device) 
    attacker = SimulatedAttack(sample_rate=16000).to(device)

    # 4. 优化器
    decoder_model = decoder.module if isinstance(decoder, DDP) else decoder
    optimizer = torch.optim.AdamW(decoder_model.parameters(), lr=LR)

    # 5. 数据加载
    NUM_WORKERS = min(4, os.cpu_count() or 4)
    train_dataset = AudioDataset(TRAIN_CSVS, sample_rate=16000, max_len=32000)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if use_ddp else None
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    
    val_dataset = AudioDataset(VAL_CSVS, sample_rate=16000, max_len=32000)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if use_ddp else None
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, sampler=val_sampler,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    if is_main_process:
        logger.info(f"Start Training: Ep={EPOCHS}, BS={BATCH_SIZE}x{ACCUM_STEPS}, Lambda={LAMBDA_WM}, StepSize={STEP_SIZE}")

    # 6. 训练循环
    for epoch in range(EPOCHS):
        if use_ddp:
            train_sampler.set_epoch(epoch)
        
        # --- 课程攻击策略 ---
        # 前5轮：攻击强度 0.0 -> 0.5
        # 5-20轮：攻击强度 0.5 -> 1.0
        if epoch < 5:
            attack_strength = (epoch / 5) * 0.5
        else:
            attack_strength = 0.5 + ((epoch - 5) / 15) * 0.5
        attack_strength = min(1.0, attack_strength)
        
        if is_main_process:
            logger.info(f"Epoch {epoch+1} | Attack Strength: {attack_strength:.2f}")

        decoder.train()
        loop = tqdm(train_loader, desc=f"Ep {epoch+1} [Train]") if is_main_process else train_loader
        
        ep_loss_rec = 0.0
        ep_loss_wm = 0.0
        optimizer.zero_grad() # 显式清零
        
        for i, wav in enumerate(loop):
            wav = wav.to(device)
            B = wav.shape[0]

            # >>> 1. 提取原始 Embed >>>
            with torch.no_grad():
                enc_out = encoder(wav)
                _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)

            # >>> 2. 注入水印 (L2 Norm) >>>
            _, o_matrix = decomp_model(spk_emb_orig)
            bits = torch.randint(0, 2, (B, 8)).to(device).float()
            
            with torch.no_grad():
                o_matrix_wm, target_norms = watermarker.embed(o_matrix, bits)
                s_wm = torch.einsum('bhn,hnd->bhd', o_matrix_wm, decomp_model.tokens).reshape(B, -1)

            # >>> 3. Decoder 生成 >>>
            out_dict = decoder(
                enc_out, eval_vq=False, vq=False,
                quantized=quantized_buf, speaker_embedding=s_wm
            )
            recon_wav = out_dict["audio"]

            # >>> 4. 模拟攻击 (关键路径) >>>
            # 必须始终经过 attack 层，哪怕 strength=0，以保证计算图一致性
            attacked_wav = attacker(recon_wav, strength=attack_strength)

            # >>> 5. 重新提取与 Loss >>>
            enc_out_att = encoder(attacked_wav)
            spk_emb_rec = torch.mean(enc_out_att, dim=2)
            
            _, o_matrix_rec = decomp_model(spk_emb_rec)
            pred_norms = torch.norm(o_matrix_rec, p=2, dim=-1) # (B, H)
            
            # 使用 Margin Loss
            loss_wm = robust_watermark_loss(pred_norms, target_norms, step_size=STEP_SIZE)
            loss_rec = reconstruction_loss(recon_wav, wav)
            
            # 加权总 Loss
            loss_total = (loss_rec + LAMBDA_WM * loss_wm) / ACCUM_STEPS

            loss_total.backward()
            
            # >>> 6. 梯度累积与更新 >>>
            if (i + 1) % ACCUM_STEPS == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            # 记录 (还原 accum 缩放)
            ep_loss_rec += loss_rec.item()
            ep_loss_wm += loss_wm.item()
            
            if is_main_process:
                loop.set_postfix(rec=loss_rec.item(), wm=loss_wm.item())

        # -----------------
        # Epoch 结束处理
        # -----------------
        if use_ddp:
            metrics = torch.tensor([ep_loss_rec, ep_loss_wm], device=device)
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            metrics /= world_size
            avg_rec = metrics[0].item() / len(train_loader)
            avg_wm = metrics[1].item() / len(train_loader)
        else:
            avg_rec = ep_loss_rec / len(train_loader)
            avg_wm = ep_loss_wm / len(train_loader)

        if is_main_process:
            logger.info(f"Train | Rec: {avg_rec:.5f} | WM: {avg_wm:.5f}")
            
            # 保存
            if (epoch + 1) % 5 == 0:
                save_path = os.path.join(CKPT_DIR, f"finetuned_decoder_epoch{epoch+1}.pth")
                torch.save(decoder_model.state_dict(), save_path)
                logger.info(f"Saved checkpoint: {save_path}")
            
            # 保存最新版
            torch.save(decoder_model.state_dict(), os.path.join(CKPT_DIR, "finetuned_decoder_last.pth"))

    if use_ddp:
        cleanup_distributed()

# -----------------------------------------------------------------------------
# 入口
# -----------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, default=None)
    parser.add_argument('--use_ddp', action='store_true')
    args = parser.parse_args()

    world_size = torch.cuda.device_count() if args.gpus is None else args.gpus
    
    if world_size > 1 or args.use_ddp:
        import torch.multiprocessing as mp
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass
        mp.spawn(main_worker, args=(world_size, True), nprocs=world_size, join=True)
    else:
        main_worker(0, 1, False)

if __name__ == "__main__":
    main()