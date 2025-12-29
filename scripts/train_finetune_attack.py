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

# =============================================================================
# 1. 环境与路径配置
# =============================================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

FACODEC_ROOT = os.path.join(ROOT, "facodec", "naturalspeech3_facodec")
if FACODEC_ROOT not in sys.path:
    sys.path.append(FACODEC_ROOT)

from ns3_codec import FACodecEncoder, FACodecDecoder
from modules.decomposition import MatrixDecomposition
from utils.dataset import AudioDataset
from utils.losses import ReconstructionLoss
from models import WatermarkEncoder, WatermarkDecoder, apply_film
from utils.wm import (
    sample_payload_batch,
    masked_bce_loss,
    masked_bit_accuracy,
)
from modules.attack import (
    AdditiveNoiseModule,
    FilteringModule,
    TemporalDistortion,
)
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# =============================================================================
# [CRITICAL FIX] Monkey Patch for "Inplace Operation" Error in DDP
# =============================================================================
from ns3_codec.alias_free_torch.resample import UpSample1d
from ns3_codec.alias_free_torch.filter import LowPassFilter1d

def upsample_forward_patched(self, x):
    _, C, _ = x.shape
    x = F.pad(x, (self.pad, self.pad), mode="replicate")
    # Fix: clone() ensures we use a new tensor, detaching from buffer version history
    f = self.filter.clone() 
    x = self.ratio * F.conv_transpose1d(
        x, f.expand(C, -1, -1), stride=self.stride, groups=C
    )
    x = x[..., self.pad_left : -self.pad_right]
    return x

def lowpass_forward_patched(self, x):
    _, C, _ = x.shape
    if self.padding:
        x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
    # Fix: clone()
    f = self.filter.clone()
    out = F.conv1d(x, f.expand(C, -1, -1), stride=self.stride, groups=C)
    return out

# Apply Patches
UpSample1d.forward = upsample_forward_patched
LowPassFilter1d.forward = lowpass_forward_patched
# =============================================================================


def setup_distributed(rank, world_size, backend='nccl'):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12365'
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_distributed():
    dist.destroy_process_group()

def main_worker(rank, world_size, use_ddp=True, resume_ckpt=None, start_epoch=0):
    # 1. 初始化
    if use_ddp and world_size > 1:
        setup_distributed(rank, world_size)
        device = torch.device(f'cuda:{rank}')
        is_main_process = (rank == 0)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        is_main_process = True
        rank = 0
        world_size = 1

    # 2. 配置
    TRAIN_CSVS = [
        # "/home/yanjunzhe/data/csvs/train_clean_360.csv",
        "/home/yanjunzhe/data/csvs/vctk_train.csv",
    ]
    VAL_CSVS = [
        # "/home/yanjunzhe/data/csvs/dev_clean.csv",
        "/home/yanjunzhe/data/csvs/vctk_val.csv",
    ]
    
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    os.makedirs(CKPT_DIR, exist_ok=True)
    
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_best.pth")
    if not os.path.exists(DECOMP_CKPT):
        DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_latest.pth")

    EPOCHS = 200
    BATCH_SIZE = 6
    ACCUM_STEPS = 4
    LR = 1e-4
    # 平衡水印准确率和音质
    LAMBDA_REC = 2.0  # 重建损失权重（增加以保护音质，特别是高频细节）
    LAMBDA_WM = 50.0  # 水印损失权重
    LAMBDA_SPK = 5.0  # 音色相似度损失权重（新增，用于保持音色）
    # 与小 batch 过拟合实验保持一致，先在 8bit 负载上充分学习并验证泛化，
    # 后续如果需要更长 payload，可在此基础上逐步增大 MAX_PAYLOAD_BITS 并重新训练。
    MAX_PAYLOAD_BITS = 16
    LEN_TOKEN_BITS = 8
    MIN_PAYLOAD_BITS = 16
    # 降低水印强度，减少音色变化和音质损失（在保持准确率的前提下尽可能降低）
    WM_STRENGTH = 0.1
    
    # 攻击类型配置: 第一阶段只使用信号处理攻击
    ATTACK_TYPE = "signal_processing"  # 第一阶段只使用信号处理攻击
    SAMPLE_RATE = 16000
    
    if is_main_process:
        logging.info("="*50)
        logging.info(f"STARTING ATTACK TRAINING (End-to-End Verification with Attacks)")
        logging.info(f"Applied Inplace-Error Patch: Yes")
        logging.info(f"Reconstruction Loss: Mel Spectrogram + L1 (保护高频细节)")
        logging.info(f"WM Strength: {WM_STRENGTH} | Lambda Rec: {LAMBDA_REC} | Lambda WM: {LAMBDA_WM} | Lambda Spk: {LAMBDA_SPK}")
        logging.info(f"Attack Type: {ATTACK_TYPE}")
        logging.info("="*50)

    # 3. 模型
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    encoder.load_state_dict(torch.load(ENC_CKPT, map_location=device))
    encoder.to(device).eval()

    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()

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
    # 现在完全冻结 FACodec 解码器，只训练水印相关模块（保持原始音质）
    for param in decoder.parameters():
        param.requires_grad = False
    decoder.to(device).eval()
    # decoder 不需要再包 DDP（没有可训练参数，避免 DDP 报错）
    decoder_model = decoder

    wm_encoder = WatermarkEncoder(
        feature_dim=256,
        hidden_dim=256,
        max_payload_bits=MAX_PAYLOAD_BITS,
        len_token_bits=LEN_TOKEN_BITS,
    ).to(device)
    wm_decoder = WatermarkDecoder(
        max_payload_bits=MAX_PAYLOAD_BITS,
        len_token_bits=LEN_TOKEN_BITS,
        token_dim=32,
        num_heads=8,
        speaker_dim=256,
        hidden_dim=256,
    ).to(device)

    if use_ddp and world_size > 1:
        # 关闭 find_unused_parameters 以提升性能（根据警告，实际上没有未使用的参数）
        wm_encoder = DDP(wm_encoder, device_ids=[rank], output_device=rank, find_unused_parameters=False)
        wm_decoder = DDP(wm_decoder, device_ids=[rank], output_device=rank, find_unused_parameters=False)

    wm_encoder_model = wm_encoder.module if isinstance(wm_encoder, DDP) else wm_encoder
    wm_decoder_model = wm_decoder.module if isinstance(wm_decoder, DDP) else wm_decoder

    # 初始化重建损失（包含 Mel 频谱损失，保护高频细节）
    criterion_rec = ReconstructionLoss(sample_rate=16000).to(device)

    # 初始化攻击模块（第一阶段只使用信号处理攻击）
    attack_modules = {}
    if ATTACK_TYPE == "signal_processing":
        # 普通信号处理攻击：噪声、滤波、时间失真
        # 每个攻击以相等概率被选择
        attack_modules["noise_white"] = AdditiveNoiseModule(noise_type="white", snr_min=10.0, snr_max=40.0).to(device)
        attack_modules["noise_pink"] = AdditiveNoiseModule(noise_type="pink", snr_min=10.0, snr_max=40.0).to(device)
        attack_modules["noise_mixed"] = AdditiveNoiseModule(noise_type="mixed", snr_min=10.0, snr_max=40.0).to(device)
        attack_modules["filter_lowpass"] = FilteringModule(sample_rate=SAMPLE_RATE).to(device)
        attack_modules["filter_highpass"] = FilteringModule(sample_rate=SAMPLE_RATE).to(device)
        attack_modules["temporal"] = TemporalDistortion(sample_rate=SAMPLE_RATE).to(device)
        attack_list = list(attack_modules.keys())
        if is_main_process:
            logging.info(f"Signal processing attacks initialized: {attack_list}")
    elif ATTACK_TYPE == "none":
        if is_main_process:
            logging.info("No attack will be applied")
    else:
        if is_main_process:
            logging.warning(f"Unknown attack type: {ATTACK_TYPE}, falling back to no attack")
        ATTACK_TYPE = "none"

    # 只优化水印编码/解码器参数
    optimizer = torch.optim.AdamW(
        list(wm_encoder.parameters()) + list(wm_decoder.parameters()),
        lr=LR,
        weight_decay=1e-5,  # 添加轻微正则化
    )
    # 添加学习率调度器：在验证准确率不提升时降低学习率
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, verbose=True, min_lr=1e-6
    )

    # 4. 数据
    # 多GPU训练时，减少每个进程的worker数量以避免CPU资源竞争
    # 总worker数 = NUM_WORKERS * world_size，应该不超过CPU核心数
    if use_ddp and world_size > 1:
        NUM_WORKERS = max(1, min(2, (os.cpu_count() or 4) // world_size))
    else:
        NUM_WORKERS = min(4, os.cpu_count() or 4)
    
    # 训练集
    train_dataset = AudioDataset(TRAIN_CSVS, sample_rate=16000, max_len=32000)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if use_ddp else None
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, 
        shuffle=(train_sampler is None), num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    
    # 验证集
    val_dataset = AudioDataset(VAL_CSVS, sample_rate=16000, max_len=32000)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if use_ddp else None
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, drop_last=False
    )

    # 记录最佳指标
    best_val_acc = -1.0
    best_val_loss = float('inf')
    
    # 加载检查点（如果提供）
    if resume_ckpt and os.path.exists(resume_ckpt):
        if is_main_process:
            logging.info(f"Loading checkpoint from {resume_ckpt}...")
        checkpoint = torch.load(resume_ckpt, map_location=device)
        
        # 加载模型权重
        if "wm_encoder" in checkpoint:
            wm_encoder_model.load_state_dict(checkpoint["wm_encoder"])
            if is_main_process:
                logging.info("Loaded wm_encoder weights from checkpoint")
        
        if "wm_decoder" in checkpoint:
            wm_decoder_model.load_state_dict(checkpoint["wm_decoder"])
            if is_main_process:
                logging.info("Loaded wm_decoder weights from checkpoint")
        
        # 加载最佳指标（如果存在）
        if "best_val_acc" in checkpoint:
            best_val_acc = checkpoint["best_val_acc"]
            if is_main_process:
                logging.info(f"Resumed best_val_acc: {best_val_acc:.4f}")
        
        if "best_val_loss" in checkpoint:
            best_val_loss = checkpoint["best_val_loss"]
            if is_main_process:
                logging.info(f"Resumed best_val_loss: {best_val_loss:.4f}")
        
        # 加载 epoch 信息（如果存在）
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
            if is_main_process:
                logging.info(f"Resuming from epoch {start_epoch}")
        
        # 加载优化器状态（如果存在）
        if "optimizer" in checkpoint and optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
            if is_main_process:
                logging.info("Loaded optimizer state from checkpoint")
        
        # 加载学习率调度器状态（如果存在）
        if "scheduler" in checkpoint and scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
            if is_main_process:
                logging.info("Loaded scheduler state from checkpoint")
        
        if is_main_process:
            logging.info(f"Successfully loaded checkpoint from {resume_ckpt}")
    elif resume_ckpt:
        if is_main_process:
            logging.warning(f"Checkpoint file not found: {resume_ckpt}, starting from scratch")

    # 5. 循环
    for epoch in range(start_epoch, EPOCHS):
        if use_ddp:
            train_sampler.set_epoch(epoch)
        
        # --- Training ---
        decoder.eval()
        wm_encoder.train()
        wm_decoder.train()
            
        loop = tqdm(train_loader, desc=f"Ep {epoch+1}/{EPOCHS} [Attack Train]") if is_main_process else train_loader
        
        ep_loss_rec, ep_loss_wm, ep_loss_spk, ep_acc = 0.0, 0.0, 0.0, 0.0
        optimizer.zero_grad()
        
        for i, wav in enumerate(loop):
            wav = wav.to(device)
            B = wav.shape[0]

            with torch.no_grad():
                enc_out = encoder(wav)
                _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)

            bits, mask, _ = sample_payload_batch(
                batch_size=B,
                max_payload_bits=MAX_PAYLOAD_BITS,
                len_token_bits=LEN_TOKEN_BITS,
                min_payload_bits=MIN_PAYLOAD_BITS,
                device=device,
            )

            wm_out = wm_encoder(bits, mask)
            spk_emb_mod = apply_film(spk_emb_orig, wm_out["gamma"], wm_out["beta"], strength=WM_STRENGTH)
            recon_vec, o_matrix = decomp_model(spk_emb_mod)

            # 生成
            out_dict = decoder(enc_out, eval_vq=False, vq=False, quantized=quantized_buf, speaker_embedding=recon_vec)
            recon_wav = out_dict["audio"]

            # 梯度检查：验证 recon_wav 的状态（decoder 冻结，所以不需要梯度是正常的）
            # if is_main_process and i == 0 and epoch == 0:
            #     logging.info(f"[Gradient Check] recon_wav shape: {recon_wav.shape}, requires_grad: {recon_wav.requires_grad}")
            #     logging.info(f"[Gradient Check] recon_wav is_leaf: {recon_wav.is_leaf}")
            #     if torch.isnan(recon_wav).any():
            #         logging.warning(f"[Gradient Check] recon_wav contains NaN!")
            #     if torch.isinf(recon_wav).any():
            #         logging.warning(f"[Gradient Check] recon_wav contains Inf!")

            # 应用攻击
            if ATTACK_TYPE == "signal_processing" and attack_modules:
                # 使用确定性的方式选择攻击，确保所有GPU在同一batch选择相同的攻击
                # 避免不同GPU处理不同复杂度的攻击导致负载不均衡
                attack_list = sorted(list(attack_modules.keys()))  # 排序确保顺序一致
                # 基于batch index和epoch的确定性选择，使用简单的模运算
                # 确保所有GPU在相同batch index和epoch下选择相同的攻击
                attack_idx = (i * 7 + epoch * 13) % len(attack_list)
                attack_name = attack_list[attack_idx]
                attack_module = attack_modules[attack_name]
                
                # 确保输入形状为 (B, C, T)
                if recon_wav.ndim == 2:
                    recon_wav_att = recon_wav.unsqueeze(1)
                else:
                    recon_wav_att = recon_wav
                
                # 应用攻击
                if isinstance(attack_module, FilteringModule):
                    # FilteringModule 需要指定 attack_type
                    if "lowpass" in attack_name:
                        attacked_wav = attack_module(recon_wav_att, attack_type="lowpass")
                    else:
                        attacked_wav = attack_module(recon_wav_att, attack_type="highpass")
                else:
                    attacked_wav = attack_module(recon_wav_att)
                
                # 对齐长度
                orig_len = recon_wav.shape[-1]
                attacked_len = attacked_wav.shape[-1]
                if attacked_len > orig_len:
                    attacked_wav = attacked_wav[..., :orig_len]
                elif attacked_len < orig_len:
                    pad_len = orig_len - attacked_len
                    attacked_wav = torch.nn.functional.pad(attacked_wav, (0, pad_len))
                
                # 恢复原始形状
                if recon_wav.ndim == 2:
                    attacked_wav = attacked_wav.squeeze(1)
                
                # 梯度检查：验证攻击后的音频状态
                # if is_main_process and i == 0 and epoch == 0:
                #     logging.info(f"[Gradient Check] Attack applied: {attack_name}")
                #     logging.info(f"[Gradient Check] attacked_wav shape: {attacked_wav.shape}, requires_grad: {attacked_wav.requires_grad}")
                #     logging.info(f"[Gradient Check] attacked_wav is_leaf: {attacked_wav.is_leaf}")
                #     # 检查 attacked_wav 是否包含 NaN 或 Inf
                #     if torch.isnan(attacked_wav).any():
                #         logging.warning(f"[Gradient Check] attacked_wav contains NaN!")
                #     if torch.isinf(attacked_wav).any():
                #         logging.warning(f"[Gradient Check] attacked_wav contains Inf!")
                #     # 检查 attacked_wav 是否与 recon_wav 有计算图连接
                #     if attacked_wav.grad_fn is not None:
                #         logging.info(f"[Gradient Check] attacked_wav has grad_fn: {type(attacked_wav.grad_fn).__name__}")
                #     else:
                #         logging.warning(f"[Gradient Check] attacked_wav has no grad_fn (may be detached)")
            else:
                # 无攻击
                attacked_wav = recon_wav 
                # if is_main_process and i == 0 and epoch == 0:
                #     logging.info(f"[Gradient Check] No attack applied, attacked_wav = recon_wav")

            # 梯度检查：验证 attacked_wav 通过冻结模块前的状态
            # if is_main_process and i == 0 and epoch == 0:
            #     logging.info(f"[Gradient Check] Before encoder: attacked_wav shape: {attacked_wav.shape}, requires_grad: {attacked_wav.requires_grad}")

            # 防护：若攻击后出现 NaN/Inf，直接替换为 0，避免后续 loss 为 NaN
            attacked_wav = torch.nan_to_num(attacked_wav, nan=0.0, posinf=1.0, neginf=-1.0)

            enc_out_att = encoder(attacked_wav)
            _, _, _, _, spk_emb_rec = decoder(enc_out_att, eval_vq=False, vq=True)
            _, o_matrix_rec = decomp_model(spk_emb_rec)

            # 梯度检查：验证关键中间变量的状态（这些来自冻结模块，不需要梯度是正常的）
            # if is_main_process and i == 0 and epoch == 0:
            #     logging.info(f"[Gradient Check] spk_emb_rec shape: {spk_emb_rec.shape}, requires_grad: {spk_emb_rec.requires_grad}")
            #     logging.info(f"[Gradient Check] o_matrix_rec shape: {o_matrix_rec.shape}, requires_grad: {o_matrix_rec.requires_grad}")
            #     if torch.isnan(spk_emb_rec).any():
            #         logging.warning(f"[Gradient Check] spk_emb_rec contains NaN!")
            #     if torch.isnan(o_matrix_rec).any():
            #         logging.warning(f"[Gradient Check] o_matrix_rec contains NaN!")

            wm_logits = wm_decoder(o_matrix_rec, decomp_model.tokens, spk_emb_rec)
            
            # 梯度检查：验证 wm_decoder 输出的梯度状态
            # if is_main_process and i == 0 and epoch == 0:
            #     logging.info(f"[Gradient Check] wm_logits shape: {wm_logits.shape}, requires_grad: {wm_logits.requires_grad}")
            #     if wm_logits.grad_fn is not None:
            #         logging.info(f"[Gradient Check] wm_logits has grad_fn: {type(wm_logits.grad_fn).__name__}")
            #     else:
            #         logging.error(f"[Gradient Check] ⚠️ wm_logits has no grad_fn! This will break gradient flow!")
            #     if torch.isnan(wm_logits).any():
            #         logging.warning(f"[Gradient Check] wm_logits contains NaN!")
            loss_wm = masked_bce_loss(wm_logits, bits, mask)
            loss_rec = criterion_rec(recon_wav, wav)  # 使用包含 Mel 频谱损失的重建损失
            acc = masked_bit_accuracy(wm_logits, bits, mask)
            
            # 添加音色相似度损失：确保修改后的 speaker embedding 与原始尽可能相似
            # 使用余弦相似度损失（1 - cosine_similarity），确保音色变化最小
            spk_emb_mod_normalized = F.normalize(spk_emb_mod, p=2, dim=1)
            spk_emb_orig_normalized = F.normalize(spk_emb_orig, p=2, dim=1)
            cosine_sim = (spk_emb_mod_normalized * spk_emb_orig_normalized).sum(dim=1).mean()
            loss_spk = 1.0 - cosine_sim  # 转换为损失（越小越好，cosine_sim 接近1时损失接近0）
            
            loss_total = (LAMBDA_REC * loss_rec + LAMBDA_WM * loss_wm + LAMBDA_SPK * loss_spk) / ACCUM_STEPS

            # 若 loss 出现 NaN/Inf，跳过该 batch，避免污染后续
            if not torch.isfinite(loss_total):
                if is_main_process:
                    logging.warning("Skip batch due to non-finite loss (nan/inf)")
                optimizer.zero_grad()
                continue

            loss_total.backward()
            
            if (i + 1) % ACCUM_STEPS == 0:
                # 现在只训练水印编码/解码器，不更新 FACodec decoder
                trainable_params = list(wm_encoder.parameters()) + list(wm_decoder.parameters())
                
                # 梯度检查：验证关键参数的梯度是否存在
                # grad_check_failed = False
                # if is_main_process and i == 0 and epoch == 0:
                #     logging.info(f"[Gradient Check] Checking gradients for {len(trainable_params)} trainable parameters...")
                # 
                # for name, param in wm_encoder.named_parameters():
                #     if param.grad is None:
                #         if is_main_process and i == 0:
                #             logging.error(f"[Gradient Check] ❌ wm_encoder.{name} has no gradient!")
                #         grad_check_failed = True
                #     elif torch.isnan(param.grad).any():
                #         if is_main_process:
                #             logging.error(f"[Gradient Check] ❌ wm_encoder.{name} has NaN gradient!")
                #         grad_check_failed = True
                #     elif is_main_process and i == 0 and epoch == 0:
                #         grad_norm = param.grad.data.norm(2).item()
                #         logging.info(f"[Gradient Check] wm_encoder.{name} grad_norm: {grad_norm:.6f}")
                # 
                # for name, param in wm_decoder.named_parameters():
                #     if param.grad is None:
                #         if is_main_process and i == 0:
                #             logging.error(f"[Gradient Check] ❌ wm_decoder.{name} has no gradient!")
                #         grad_check_failed = True
                #     elif torch.isnan(param.grad).any():
                #         if is_main_process:
                #             logging.error(f"[Gradient Check] ❌ wm_decoder.{name} has NaN gradient!")
                #         grad_check_failed = True
                #     elif is_main_process and i == 0 and epoch == 0:
                #         grad_norm = param.grad.data.norm(2).item()
                #         logging.info(f"[Gradient Check] wm_decoder.{name} grad_norm: {grad_norm:.6f}")
                # 
                # if is_main_process and i == 0 and epoch == 0:
                #     # 计算总梯度范数
                #     total_grad_norm = 0.0
                #     for param in trainable_params:
                #         if param.grad is not None:
                #             total_grad_norm += param.grad.data.norm(2).item() ** 2
                #     total_grad_norm = total_grad_norm ** 0.5
                #     logging.info(f"[Gradient Check] Total gradient norm before clipping: {total_grad_norm:.6f}")
                
                # 放宽梯度裁剪，允许更大的梯度更新（从 1.0 提升到 5.0）
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                
                # if is_main_process and i == 0 and epoch == 0:
                #     logging.info(f"[Gradient Check] Gradient norm after clipping: {grad_norm:.6f}")
                # 
                # if grad_check_failed:
                #     if is_main_process:
                #         logging.error("[Gradient Check] ❌ Gradient check failed! Some parameters have no gradient or NaN gradient.")
                #         logging.error("[Gradient Check] This may indicate that the attack module is breaking the gradient flow.")
                
                optimizer.step()
                optimizer.zero_grad()

            ep_loss_rec += loss_rec.item()
            ep_loss_wm += loss_wm.item()
            ep_loss_spk += loss_spk.item()
            # acc 已经是 float，不需要再 .item()
            ep_acc += acc
            
            if is_main_process:
                loop.set_postfix(rec=f"{loss_rec.item():.4f}", wm=f"{loss_wm.item():.4f}", spk=f"{loss_spk.item():.4f}", acc=f"{acc:.4f}")

        # --- Validation ---
        decoder.eval() 
        wm_encoder.eval()
        wm_decoder.eval()
        
        val_loss_rec, val_loss_wm, val_loss_spk, val_acc = 0.0, 0.0, 0.0, 0.0
        if is_main_process:
            val_loop = tqdm(val_loader, desc=f"Ep {epoch+1}/{EPOCHS} [Validation]")
        else:
            val_loop = val_loader
            
        with torch.no_grad():
            for wav in val_loop:
                wav = wav.to(device)
                B = wav.shape[0]
                
                enc_out = encoder(wav)
                _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)

                bits, mask, _ = sample_payload_batch(
                    batch_size=B,
                    max_payload_bits=MAX_PAYLOAD_BITS,
                    len_token_bits=LEN_TOKEN_BITS,
                    min_payload_bits=MIN_PAYLOAD_BITS,
                    device=device,
                )

                wm_out = wm_encoder(bits, mask)
                spk_emb_mod = apply_film(spk_emb_orig, wm_out["gamma"], wm_out["beta"], strength=WM_STRENGTH)
                recon_vec, o_matrix = decomp_model(spk_emb_mod)
                
                out_dict = decoder(enc_out, eval_vq=False, vq=False, quantized=quantized_buf, speaker_embedding=recon_vec)
                recon_wav = out_dict["audio"]
                
                enc_out_att = encoder(recon_wav)
                _, _, _, _, spk_emb_rec = decoder(enc_out_att, eval_vq=False, vq=True)
                _, o_matrix_rec = decomp_model(spk_emb_rec)
                
                wm_logits = wm_decoder(o_matrix_rec, decomp_model.tokens, spk_emb_rec)
                v_loss_wm = masked_bce_loss(wm_logits, bits, mask)
                v_loss_rec = criterion_rec(recon_wav, wav)  # 使用包含 Mel 频谱损失的重建损失
                v_acc = masked_bit_accuracy(wm_logits, bits, mask)
                
                # 验证阶段的音色相似度损失
                spk_emb_mod_normalized = F.normalize(spk_emb_mod, p=2, dim=1)
                spk_emb_orig_normalized = F.normalize(spk_emb_orig, p=2, dim=1)
                v_cosine_sim = (spk_emb_mod_normalized * spk_emb_orig_normalized).sum(dim=1).mean()
                v_loss_spk = 1.0 - v_cosine_sim
                
                val_loss_rec += v_loss_rec.item()
                val_loss_wm += v_loss_wm.item()
                val_loss_spk += v_loss_spk.item()
                # v_acc 同样是 float
                val_acc += v_acc

        # --- Aggregation & Saving ---
        if use_ddp:
            # Aggregate Train
            tr_metrics = torch.tensor([ep_loss_rec, ep_loss_wm, ep_loss_spk, ep_acc], device=device)
            dist.all_reduce(tr_metrics, op=dist.ReduceOp.SUM)
            tr_metrics /= world_size
            avg_tr_rec = tr_metrics[0].item() / len(train_loader)
            avg_tr_wm = tr_metrics[1].item() / len(train_loader)
            avg_tr_spk = tr_metrics[2].item() / len(train_loader)
            avg_tr_acc = tr_metrics[3].item() / len(train_loader)
            
            # Aggregate Val
            val_metrics = torch.tensor([val_loss_rec, val_loss_wm, val_loss_spk, val_acc], device=device)
            dist.all_reduce(val_metrics, op=dist.ReduceOp.SUM)
            val_metrics /= world_size
            avg_val_rec = val_metrics[0].item() / len(val_loader)
            avg_val_wm = val_metrics[1].item() / len(val_loader)
            avg_val_spk = val_metrics[2].item() / len(val_loader)
            avg_val_acc = val_metrics[3].item() / len(val_loader)
        else:
            avg_tr_rec = ep_loss_rec / len(train_loader)
            avg_tr_wm = ep_loss_wm / len(train_loader)
            avg_tr_spk = ep_loss_spk / len(train_loader)
            avg_tr_acc = ep_acc / len(train_loader)
            
            avg_val_rec = val_loss_rec / len(val_loader)
            avg_val_wm = val_loss_wm / len(val_loader)
            avg_val_spk = val_loss_spk / len(val_loader)
            avg_val_acc = val_acc / len(val_loader)

        # 计算总验证 Loss 用于比较
        avg_val_total = LAMBDA_REC * avg_val_rec + LAMBDA_WM * avg_val_wm

        if is_main_process:
            logging.info(
                f"Ep {epoch+1} | "
                f"Train[Rec:{avg_tr_rec:.4f} WM:{avg_tr_wm:.4f} Spk:{avg_tr_spk:.4f} Acc:{avg_tr_acc:.4f}] | "
                f"Val[Rec:{avg_val_rec:.4f} WM:{avg_val_wm:.4f} Spk:{avg_val_spk:.4f} Acc:{avg_val_acc:.4f} Total:{avg_val_total:.4f}]"
            )
            # 使用验证准确率更新学习率（scheduler 期望更高的值更好，所以用 acc）
            scheduler.step(avg_val_acc)
            
            ckpt_payload = {
                "decoder": decoder_model.state_dict(),
                "wm_encoder": wm_encoder_model.state_dict(),
                "wm_decoder": wm_decoder_model.state_dict(),
                "epoch": epoch,
                "best_val_acc": best_val_acc,
                "best_val_loss": best_val_loss,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }

            # 1. 保存 Latest
            save_path = os.path.join(CKPT_DIR, "decoder_latest_16+spk_attack1.pth")
            torch.save(ckpt_payload, save_path)
            
            # 2. 保存 Best Acc
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                # 更新检查点中的 best_val_acc
                ckpt_payload["best_val_acc"] = best_val_acc
                save_path = os.path.join(CKPT_DIR, "decoder_best_acc_16+spk_attack1.pth")
                torch.save(ckpt_payload, save_path)
                logging.info(f"✨ New Best Acc: {best_val_acc:.4f} saved to {save_path}")

            # 3. 保存 Best Loss
            if avg_val_total < best_val_loss:
                best_val_loss = avg_val_total
                # 更新检查点中的 best_val_loss
                ckpt_payload["best_val_loss"] = best_val_loss
                save_path = os.path.join(CKPT_DIR, "decoder_best_loss_16+spk_attack1.pth")
                torch.save(ckpt_payload, save_path)
                logging.info(f"📉 New Best Loss: {best_val_loss:.4f} saved to {save_path}")

            # # 4. 定期备份
            # if (epoch + 1) % 5 == 0:
            #     bk_path = os.path.join(CKPT_DIR, f"finetuned_decoder_epoch{epoch+1}.pth")
            #     torch.save(ckpt_payload, bk_path)

    if use_ddp:
        cleanup_distributed()

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train watermark model with attacks")
    parser.add_argument('--gpus', type=int, default=None, help='Number of GPUs to use')
    parser.add_argument('--use_ddp', action='store_true', help='Use DistributedDataParallel')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    parser.add_argument('--resume', type=str, default=None, 
                        help='Path to checkpoint file to resume from (e.g., decoder_best_acc_16+spk_attack1.pth)')
    parser.add_argument('--start_epoch', type=int, default=0, 
                        help='Starting epoch (will be overridden by checkpoint if it contains epoch info)')
    args = parser.parse_args()
    
    world_size = torch.cuda.device_count() if args.gpus is None else args.gpus
    
    # 如果提供了检查点路径，验证文件是否存在
    resume_ckpt = None
    if args.resume:
        if os.path.exists(args.resume):
            resume_ckpt = args.resume
            print(f"Will resume training from checkpoint: {resume_ckpt}")
        else:
            print(f"Warning: Checkpoint file not found: {args.resume}, will start from scratch")
    
    if world_size > 1 or args.use_ddp:
        import torch.multiprocessing as mp
        try: 
            mp.set_start_method('spawn', force=True)
        except RuntimeError: 
            pass
        mp.spawn(main_worker, args=(world_size, True, resume_ckpt, args.start_epoch), nprocs=world_size, join=True)
    else:
        main_worker(0, 1, False, resume_ckpt, args.start_epoch)

if __name__ == "__main__":
    main()