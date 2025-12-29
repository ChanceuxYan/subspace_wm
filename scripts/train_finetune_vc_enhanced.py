"""
增强版VC攻击训练脚本 - 使用增强的水印编码器和解码器

主要改进：
1. 使用增强版编码器和解码器
2. 添加特征一致性损失
3. 可选的特征对齐损失
4. 渐进式训练策略
"""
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
# 路径配置（与原版相同）
# =============================================================================
try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _script_dir = os.path.dirname(os.path.abspath(sys.argv[0]))

ROOT = os.path.abspath(os.path.join(_script_dir, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FACODEC_ROOT = os.path.join(ROOT, "facodec", "naturalspeech3_facodec")
if FACODEC_ROOT not in sys.path:
    sys.path.insert(0, FACODEC_ROOT)

from ns3_codec import FACodecEncoder, FACodecDecoder
from modules.decomposition import MatrixDecomposition
from utils.dataset import AudioDataset
from utils.losses import ReconstructionLoss
# 使用增强版模型和损失
from models import (
    WatermarkEncoderEnhanced,
    WatermarkDecoderEnhanced,
    apply_film,
)
from utils.losses_enhanced import RobustWatermarkLoss, FeatureConsistencyLoss
from utils.wm import (
    sample_payload_batch,
    masked_bce_loss,
    masked_bit_accuracy,
)
from modules.attack import RVCAttackModule
import random
import atexit
import signal
import glob
import shutil

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 抑制VC相关的日志输出
logging.getLogger('modules.attack').setLevel(logging.WARNING)
vc_logger_names = [
    'agent.inferencer',
    'agent',
    'util',
    'util.config',
    'preprocessor',
]
for logger_name in vc_logger_names:
    try:
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.ERROR)
        logger.propagate = False
    except:
        pass

# 全局变量：记录所有创建的临时目录
_temp_dirs = set()

def cleanup_temp_files():
    """清理所有 VC 攻击创建的临时文件"""
    for temp_dir in _temp_dirs.copy():
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                _temp_dirs.discard(temp_dir)
        except Exception as e:
            logging.warning(f"Failed to remove temp dir {temp_dir}: {e}")
    
    patterns = [
        "/tmp/againvc_attack_*",
        "/tmp/freevc_attack_*",
        "/tmp/vqmivc_attack_*",
        "/tmp/rvc_attack_*",
    ]
    for pattern in patterns:
        for temp_path in glob.glob(pattern):
            try:
                if os.path.isdir(temp_path):
                    shutil.rmtree(temp_path)
                elif os.path.isfile(temp_path):
                    os.remove(temp_path)
            except Exception as e:
                logging.warning(f"Failed to remove temp path {temp_path}: {e}")

def signal_handler(signum, frame):
    """处理退出信号，清理临时文件"""
    cleanup_temp_files()
    sys.exit(0)

atexit.register(cleanup_temp_files)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# =============================================================================
# Monkey Patch for "Inplace Operation" Error in DDP
# =============================================================================
from ns3_codec.alias_free_torch.resample import UpSample1d
from ns3_codec.alias_free_torch.filter import LowPassFilter1d

def upsample_forward_patched(self, x):
    _, C, _ = x.shape
    x = F.pad(x, (self.pad, self.pad), mode="replicate")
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
    f = self.filter.clone()
    out = F.conv1d(x, f.expand(C, -1, -1), stride=self.stride, groups=C)
    return out

UpSample1d.forward = upsample_forward_patched
LowPassFilter1d.forward = lowpass_forward_patched


def setup_distributed(rank, world_size, backend='nccl'):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12345'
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
        "/home/yanjunzhe/data/csvs/vctk_train.csv",
    ]
    VAL_CSVS = [
        "/home/yanjunzhe/data/csvs/vctk_val.csv",
    ]
    
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    os.makedirs(CKPT_DIR, exist_ok=True)
    
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_best.pth")
    if not os.path.exists(DECOMP_CKPT):
        DECOMP_CKPT = os.path.join(CKPT_DIR, "decomposition_basis_latest.pth")

    # 训练配置
    TEST_MODE = False
    if TEST_MODE:
        EPOCHS = 2
        BATCH_SIZE = 2
        ACCUM_STEPS = 2
        MAX_TRAIN_BATCHES = 5
        MAX_VAL_BATCHES = 3
    else:
        EPOCHS = 500
        BATCH_SIZE = 4
        ACCUM_STEPS = 4
        MAX_TRAIN_BATCHES = None
        MAX_VAL_BATCHES = None
    
    LR = 1e-4
    
    # 损失权重配置
    LAMBDA_REC = 2.0
    LAMBDA_WM = 50.0
    LAMBDA_SPK = 5.0
    # 新增：特征一致性损失权重
    LAMBDA_CONSISTENCY = 2.0  # 特征一致性损失权重
    
    MAX_PAYLOAD_BITS = 16
    LEN_TOKEN_BITS = 8
    MIN_PAYLOAD_BITS = 16
    
    WM_STRENGTH = 0.1  
    
    ATTACK_TYPE = "vc"
    SAMPLE_RATE = 16000
    
    # 渐进式训练配置
    PROGRESSIVE_TRAINING = True
    if PROGRESSIVE_TRAINING:
        # 第一阶段：无攻击训练（前20%的epoch）
        NO_ATTACK_EPOCHS = int(EPOCHS * 0.2)
        # 第二阶段：单一VC训练（20%-50%的epoch）
        SINGLE_VC_EPOCHS = int(EPOCHS * 0.3)
        # 第三阶段：多种VC混合训练（50%-100%的epoch）
    else:
        NO_ATTACK_EPOCHS = 0
        SINGLE_VC_EPOCHS = 0
    
    if is_main_process:
        logging.info("="*50)
        logging.info(f"STARTING ENHANCED ATTACK TRAINING")
        logging.info(f"Enhanced Encoder: Yes (3-layer GRU)")
        logging.info(f"Enhanced Decoder: Yes (Full Enhanced with Transformer + FeatureAlignment)")
        logging.info(f"Feature Consistency Loss: Yes (Lambda={LAMBDA_CONSISTENCY})")
        logging.info(f"Progressive Training: {PROGRESSIVE_TRAINING}")
        logging.info(f"WM Strength: {WM_STRENGTH} | Lambda Rec: {LAMBDA_REC} | Lambda WM: {LAMBDA_WM} | Lambda Spk: {LAMBDA_SPK}")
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
    for param in decoder.parameters():
        param.requires_grad = False
    decoder.to(device).eval()
    decoder_model = decoder

    # 使用增强版编码器
    wm_encoder = WatermarkEncoderEnhanced(
        feature_dim=256,
        hidden_dim=256,
        max_payload_bits=MAX_PAYLOAD_BITS,
        len_token_bits=LEN_TOKEN_BITS,
        num_layers=3,  # 增加到3层
        dropout=0.1,
        use_transformer=True,  # 可选：设置为True使用Transformer
    ).to(device)
    
    # 使用增强版解码器（完整版，带Transformer和特征对齐）
    wm_decoder = WatermarkDecoderEnhanced(
        max_payload_bits=MAX_PAYLOAD_BITS,
        len_token_bits=LEN_TOKEN_BITS,
        token_dim=32,
        num_heads=8,
        speaker_dim=256,
        hidden_dim=256,
        dropout=0.1,
        use_feature_alignment=True,  # 启用特征对齐
        use_transformer=True,        # 启用Transformer编码器
        transformer_layers=2,        # Transformer层数
    ).to(device)

    if use_ddp and world_size > 1:
        wm_encoder = DDP(wm_encoder, device_ids=[rank], output_device=rank, find_unused_parameters=False)
        wm_decoder = DDP(wm_decoder, device_ids=[rank], output_device=rank, find_unused_parameters=False)

    wm_encoder_model = wm_encoder.module if isinstance(wm_encoder, DDP) else wm_encoder
    wm_decoder_model = wm_decoder.module if isinstance(wm_decoder, DDP) else wm_decoder

    # 初始化损失函数
    criterion_rec = ReconstructionLoss(sample_rate=16000).to(device)
    criterion_consistency = FeatureConsistencyLoss(consistency_dim=4, temperature=0.1).to(device)

    # 初始化 VC 攻击模块
    vc_modules = {}
    
    if ATTACK_TYPE == "vc":
        if is_main_process:
            logging.info("Initializing VC attack modules (FreeVC, AgainVC, VQMIVC)...")
        
        import tempfile
        vc_temp_base = tempfile.mkdtemp(prefix="vc_training_")
        _temp_dirs.add(vc_temp_base)
        
        # FreeVC
        rvc_freevc = RVCAttackModule(vc_type="freevc", device=device, temp_dir=vc_temp_base)
        if rvc_freevc.is_available:
            vc_modules["freevc"] = rvc_freevc
            if is_main_process:
                logging.info("FreeVC attack module initialized")
        
        # AgainVC
        rvc_againvc = RVCAttackModule(vc_type="againvc", device=device, temp_dir=vc_temp_base)
        if rvc_againvc.is_available:
            vc_modules["againvc"] = rvc_againvc
            if is_main_process:
                logging.info("AgainVC attack module initialized")
        
        # VQMIVC
        rvc_vqmivc = RVCAttackModule(vc_type="vqmivc", device=device, temp_dir=vc_temp_base)
        if rvc_vqmivc.is_available:
            vc_modules["vqmivc"] = rvc_vqmivc
            if is_main_process:
                logging.info("VQMIVC attack module initialized")
        
        if len(vc_modules) == 0:
            if is_main_process:
                logging.error("No VC attack modules available, falling back to no attack")
            ATTACK_TYPE = "none"
        else:
            vc_list = list(vc_modules.keys())
            if is_main_process:
                logging.info(f"VC attack modules initialized: {vc_list}")

    # 优化器
    optimizer = torch.optim.AdamW(
        list(wm_encoder.parameters()) + list(wm_decoder.parameters()),
        lr=LR,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, verbose=True, min_lr=1e-6
    )

    # 4. 数据
    NUM_WORKERS = 0
    
    train_dataset = AudioDataset(TRAIN_CSVS, sample_rate=16000, max_len=32000)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if use_ddp else None
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, 
        shuffle=(train_sampler is None), num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    
    val_dataset = AudioDataset(VAL_CSVS, sample_rate=16000, max_len=32000)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if use_ddp else None
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, drop_last=False
    )

    # 记录最佳指标
    best_val_acc = -1.0
    best_val_loss = float('inf')
    
    # 加载检查点
    if resume_ckpt and os.path.exists(resume_ckpt):
        if is_main_process:
            logging.info(f"Loading checkpoint from {resume_ckpt}...")
        checkpoint = torch.load(resume_ckpt, map_location=device)
        
        if "wm_encoder" in checkpoint:
            wm_encoder_model.load_state_dict(checkpoint["wm_encoder"])
        if "wm_decoder" in checkpoint:
            wm_decoder_model.load_state_dict(checkpoint["wm_decoder"])
        if "best_val_acc" in checkpoint:
            best_val_acc = checkpoint["best_val_acc"]
        if "best_val_loss" in checkpoint:
            best_val_loss = checkpoint["best_val_loss"]
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

    # 5. 训练循环
    for epoch in range(start_epoch, EPOCHS):
        if use_ddp:
            train_sampler.set_epoch(epoch)
        
        # 渐进式训练：确定当前阶段使用的攻击类型
        if PROGRESSIVE_TRAINING:
            if epoch < NO_ATTACK_EPOCHS:
                current_attack_type = "none"
                current_vc_list = []
            elif epoch < NO_ATTACK_EPOCHS + SINGLE_VC_EPOCHS:
                current_attack_type = "vc"
                # 只使用第一个VC
                current_vc_list = [list(vc_modules.keys())[0]] if vc_modules else []
            else:
                current_attack_type = "vc"
                current_vc_list = list(vc_modules.keys())
        else:
            current_attack_type = ATTACK_TYPE
            current_vc_list = list(vc_modules.keys()) if vc_modules else []
        
        # --- Training ---
        decoder.eval()
        wm_encoder.train()
        wm_decoder.train()
            
        if TEST_MODE and MAX_TRAIN_BATCHES:
            train_loader_iter = iter(train_loader)
            loop_list = [next(train_loader_iter) for _ in range(min(MAX_TRAIN_BATCHES, len(train_loader)))]
            if is_main_process:
                loop = tqdm(loop_list, desc=f"Ep {epoch+1}/{EPOCHS} [Enhanced Train] (Test Mode)")
            else:
                loop = loop_list
        else:
            loop = tqdm(train_loader, desc=f"Ep {epoch+1}/{EPOCHS} [Enhanced Train]") if is_main_process else train_loader
        
        ep_loss_rec, ep_loss_wm, ep_loss_spk, ep_loss_consistency, ep_acc = 0.0, 0.0, 0.0, 0.0, 0.0
        optimizer.zero_grad()
        
        for i, wav in enumerate(loop):
            if TEST_MODE and MAX_TRAIN_BATCHES and i >= MAX_TRAIN_BATCHES:
                break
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

            # 应用攻击（根据渐进式训练策略）
            if current_attack_type == "vc" and current_vc_list:
                vc_list = sorted(current_vc_list)
                vc_idx = (i * 7 + epoch * 13) % len(vc_list)
                vc_name = vc_list[vc_idx]
                vc_module = vc_modules[vc_name]
                
                if recon_wav.ndim == 2:
                    recon_wav_att = recon_wav.unsqueeze(1)
                else:
                    recon_wav_att = recon_wav
                
                target_audio_list = []
                for j in range(B):
                    candidates = [k for k in range(B) if k != j]
                    if len(candidates) > 0:
                        target_idx = candidates[(j + i + epoch) % len(candidates)]
                    else:
                        target_idx = j
                    target_audio_list.append(recon_wav_att[target_idx:target_idx+1])
                
                target_audio = torch.cat(target_audio_list, dim=0)
                
                try:
                    attacked_wav = vc_module(recon_wav_att, target_audio=target_audio)
                    
                    orig_len = recon_wav.shape[-1]
                    attacked_len = attacked_wav.shape[-1]
                    if attacked_len > orig_len:
                        attacked_wav = attacked_wav[..., :orig_len]
                    elif attacked_len < orig_len:
                        pad_len = orig_len - attacked_len
                        attacked_wav = torch.nn.functional.pad(attacked_wav, (0, pad_len))
                    
                    if recon_wav.ndim == 2:
                        attacked_wav = attacked_wav.squeeze(1)
                    
                    if torch.isnan(attacked_wav).any() or torch.isinf(attacked_wav).any():
                        attacked_wav = recon_wav
                        
                except Exception as e:
                    attacked_wav = recon_wav
            else:
                attacked_wav = recon_wav

            attacked_wav = torch.nan_to_num(attacked_wav, nan=0.0, posinf=1.0, neginf=-1.0)

            enc_out_att = encoder(attacked_wav)
            _, _, _, _, spk_emb_rec = decoder(enc_out_att, eval_vq=False, vq=True)
            _, o_matrix_rec = decomp_model(spk_emb_rec)

            wm_logits = wm_decoder(o_matrix_rec, decomp_model.tokens, spk_emb_rec)
            
            loss_wm = masked_bce_loss(wm_logits, bits, mask)
            loss_rec = criterion_rec(recon_wav, wav)
            acc = masked_bit_accuracy(wm_logits, bits, mask)
            
            # 音色相似度损失
            spk_emb_mod_normalized = F.normalize(spk_emb_mod, p=2, dim=1)
            spk_emb_orig_normalized = F.normalize(spk_emb_orig, p=2, dim=1)
            cosine_sim = (spk_emb_mod_normalized * spk_emb_orig_normalized).sum(dim=1).mean()
            loss_spk = 1.0 - cosine_sim
            
            # 新增：特征一致性损失
            loss_consistency = criterion_consistency(o_matrix, o_matrix_rec)
            
            loss_total = (
                LAMBDA_REC * loss_rec + 
                LAMBDA_WM * loss_wm + 
                LAMBDA_SPK * loss_spk +
                LAMBDA_CONSISTENCY * loss_consistency
            ) / ACCUM_STEPS

            if not torch.isfinite(loss_total):
                if is_main_process:
                    logging.warning("Skip batch due to non-finite loss (nan/inf)")
                optimizer.zero_grad()
                continue

            loss_total.backward()
            
            if (i + 1) % ACCUM_STEPS == 0:
                trainable_params = list(wm_encoder.parameters()) + list(wm_decoder.parameters())
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 5.0)
                optimizer.step()
                optimizer.zero_grad()

            ep_loss_rec += loss_rec.item()
            ep_loss_wm += loss_wm.item()
            ep_loss_spk += loss_spk.item()
            ep_loss_consistency += loss_consistency.item()
            ep_acc += acc
            
            if is_main_process:
                loop.set_postfix(
                    rec=f"{loss_rec.item():.4f}", 
                    wm=f"{loss_wm.item():.4f}", 
                    spk=f"{loss_spk.item():.4f}",
                    cons=f"{loss_consistency.item():.4f}",
                    acc=f"{acc:.4f}"
                )

        # --- Validation ---
        decoder.eval() 
        wm_encoder.eval()
        wm_decoder.eval()
        
        val_loss_rec, val_loss_wm, val_loss_spk, val_loss_consistency, val_acc = 0.0, 0.0, 0.0, 0.0, 0.0
        
        if TEST_MODE and MAX_VAL_BATCHES:
            val_loader_iter = iter(val_loader)
            val_loop_list = [next(val_loader_iter) for _ in range(min(MAX_VAL_BATCHES, len(val_loader)))]
            if is_main_process:
                val_loop = tqdm(val_loop_list, desc=f"Ep {epoch+1}/{EPOCHS} [Validation] (Test Mode)")
            else:
                val_loop = val_loop_list
        else:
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
                v_loss_rec = criterion_rec(recon_wav, wav)
                v_acc = masked_bit_accuracy(wm_logits, bits, mask)
                
                spk_emb_mod_normalized = F.normalize(spk_emb_mod, p=2, dim=1)
                spk_emb_orig_normalized = F.normalize(spk_emb_orig, p=2, dim=1)
                v_cosine_sim = (spk_emb_mod_normalized * spk_emb_orig_normalized).sum(dim=1).mean()
                v_loss_spk = 1.0 - v_cosine_sim
                
                v_loss_consistency = criterion_consistency(o_matrix, o_matrix_rec)
                
                val_loss_rec += v_loss_rec.item()
                val_loss_wm += v_loss_wm.item()
                val_loss_spk += v_loss_spk.item()
                val_loss_consistency += v_loss_consistency.item()
                val_acc += v_acc

        # --- Aggregation & Saving ---
        actual_train_batches = MAX_TRAIN_BATCHES if (TEST_MODE and MAX_TRAIN_BATCHES) else len(train_loader)
        actual_val_batches = MAX_VAL_BATCHES if (TEST_MODE and MAX_VAL_BATCHES) else len(val_loader)
        
        if use_ddp:
            tr_metrics = torch.tensor([ep_loss_rec, ep_loss_wm, ep_loss_spk, ep_loss_consistency, ep_acc], device=device)
            dist.all_reduce(tr_metrics, op=dist.ReduceOp.SUM)
            tr_metrics /= world_size
            avg_tr_rec = tr_metrics[0].item() / actual_train_batches
            avg_tr_wm = tr_metrics[1].item() / actual_train_batches
            avg_tr_spk = tr_metrics[2].item() / actual_train_batches
            avg_tr_consistency = tr_metrics[3].item() / actual_train_batches
            avg_tr_acc = tr_metrics[4].item() / actual_train_batches
            
            val_metrics = torch.tensor([val_loss_rec, val_loss_wm, val_loss_spk, val_loss_consistency, val_acc], device=device)
            dist.all_reduce(val_metrics, op=dist.ReduceOp.SUM)
            val_metrics /= world_size
            avg_val_rec = val_metrics[0].item() / actual_val_batches
            avg_val_wm = val_metrics[1].item() / actual_val_batches
            avg_val_spk = val_metrics[2].item() / actual_val_batches
            avg_val_consistency = val_metrics[3].item() / actual_val_batches
            avg_val_acc = val_metrics[4].item() / actual_val_batches
        else:
            avg_tr_rec = ep_loss_rec / actual_train_batches
            avg_tr_wm = ep_loss_wm / actual_train_batches
            avg_tr_spk = ep_loss_spk / actual_train_batches
            avg_tr_consistency = ep_loss_consistency / actual_train_batches
            avg_tr_acc = ep_acc / actual_train_batches
            
            avg_val_rec = val_loss_rec / actual_val_batches
            avg_val_wm = val_loss_wm / actual_val_batches
            avg_val_spk = val_loss_spk / actual_val_batches
            avg_val_consistency = val_loss_consistency / actual_val_batches
            avg_val_acc = val_acc / actual_val_batches

        avg_val_total = LAMBDA_REC * avg_val_rec + LAMBDA_WM * avg_val_wm + LAMBDA_CONSISTENCY * avg_val_consistency

        if is_main_process:
            logging.info(
                f"Ep {epoch+1} | "
                f"Train[Rec:{avg_tr_rec:.4f} WM:{avg_tr_wm:.4f} Spk:{avg_tr_spk:.4f} Cons:{avg_tr_consistency:.4f} Acc:{avg_tr_acc:.4f}] | "
                f"Val[Rec:{avg_val_rec:.4f} WM:{avg_val_wm:.4f} Spk:{avg_val_spk:.4f} Cons:{avg_val_consistency:.4f} Acc:{avg_val_acc:.4f} Total:{avg_val_total:.4f}]"
            )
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

            save_path = os.path.join(CKPT_DIR, "decoder_latest_16+spk_enhancedVC.pth")
            torch.save(ckpt_payload, save_path)
            
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                ckpt_payload["best_val_acc"] = best_val_acc
                save_path = os.path.join(CKPT_DIR, "decoder_best_acc_16+spk_enhancedVC.pth")
                torch.save(ckpt_payload, save_path)
                logging.info(f"✨ New Best Acc: {best_val_acc:.4f} saved to {save_path}")

            if avg_val_total < best_val_loss:
                best_val_loss = avg_val_total
                ckpt_payload["best_val_loss"] = best_val_loss
                save_path = os.path.join(CKPT_DIR, "decoder_best_loss_16+spk_enhancedVC.pth")
                torch.save(ckpt_payload, save_path)
                logging.info(f"📉 New Best Loss: {best_val_loss:.4f} saved to {save_path}")

    if is_main_process:
        cleanup_temp_files()
    
    if use_ddp:
        cleanup_distributed()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train enhanced watermark model with VC attacks")
    parser.add_argument('--gpus', type=int, default=None, help='Number of GPUs to use')
    parser.add_argument('--use_ddp', action='store_true', help='Use DistributedDataParallel')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint file to resume from')
    parser.add_argument('--start_epoch', type=int, default=0, help='Starting epoch')
    args = parser.parse_args()
    
    world_size = torch.cuda.device_count() if args.gpus is None else args.gpus
    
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

