import os
import sys

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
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
from modules.watermarker import SVDWatermarker  # noqa: E402
from modules.attack import SimulatedAttack  # noqa: E402
from utils.dataset import AudioDataset  # noqa: E402
from utils.losses import robust_watermark_loss, ReconstructionLoss  # noqa: E402


def setup_distributed(rank, world_size, backend='nccl'):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    """清理分布式训练环境"""
    dist.destroy_process_group()


def main_worker(rank, world_size, use_ddp=True, resume_path=None):
    """单个训练进程的主函数"""
    # 初始化分布式训练
    if use_ddp and world_size > 1:
        setup_distributed(rank, world_size)
        device = torch.device(f'cuda:{rank}')
        is_main_process = (rank == 0)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        is_main_process = True
        rank = 0
        world_size = 1
    # 可选：通过环境变量 CPU_SET 限制当前进程 CPU 亲和性（仅在主进程）
    if is_main_process:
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
    
    if is_main_process:
        rank_str = f"{rank}/{world_size-1}" if world_size > 1 else "0/0"
        print(f"Using device: {device}, Rank: {rank_str}, DDP: {use_ddp and world_size > 1}")
    
    # 1. 配置
    TRAIN_CSVS = [
        "/home/yanjunzhe/data/csvs/train_clean_100.csv",
        "/home/yanjunzhe/data/csvs/vctk_train.csv",
    ]
    VAL_CSVS = [
        "/home/yanjunzhe/data/csvs/dev_clean.csv",
        "/home/yanjunzhe/data/csvs/vctk_val.csv",
    ]
    CKPT_DIR = os.path.join(ROOT, "ckpts")
    os.makedirs(CKPT_DIR, exist_ok=True)
    
    ENC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_encoder.bin")
    DEC_CKPT = os.path.join(FACODEC_ROOT, "ns3_facodec_decoder.bin")
    
    # 注意：这里优先加载 best 权重，因为你刚才已经跑通了测试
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
    
    # 2. 模型准备
    if is_main_process:
        print("Loading models...")
    
    # Encoder (Frozen) - 每个进程都需要加载
    encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
    encoder.load_state_dict(torch.load(ENC_CKPT, map_location=device))
    encoder.to(device).eval()
    
    # Decomposition (Frozen) - 每个进程都需要加载
    decomp_model = MatrixDecomposition(input_dim=256, num_heads=8, num_tokens=1000, token_dim=32)
    decomp_model.load_state_dict(torch.load(DECOMP_CKPT, map_location=device))
    decomp_model.to(device).eval()
    
    # Decoder (Trainable) - 需要 DDP 包装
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
    decoder.to(device)
    
    # 可选：从指定 ckpt 恢复继续训练（仅加载 decoder 可训练部分）
    if resume_path:
        if os.path.exists(resume_path):
            decoder.load_state_dict(torch.load(resume_path, map_location=device), strict=False)
            if is_main_process:
                print(f"Resumed decoder weights from: {resume_path}")
        else:
            if is_main_process:
                print(f"[Resume] Path not found, skip: {resume_path}")
    
    # ================= [关键修改] 冻结提取器，只训练生成器 =================
    # 1. 先冻结所有参数
    for param in decoder.parameters():
        param.requires_grad = False
    
    # 2. 只解冻负责"生成音频"的模块
    #    - decoder.model: 核心的上采样生成网络 (HiFi-GAN 结构)
    #    - decoder.timbre_linear: 将音色向量映射为 Style 的层
    #    - decoder.timbre_norm: Style Adaptive Layer Norm 的参数（虽然 elementwise_affine=False，但确保一致性）
    trainable_modules = [decoder.model, decoder.timbre_linear]
    # timbre_norm 如果 elementwise_affine=False 则没有参数，但为了代码一致性也加入
    if hasattr(decoder.timbre_norm, 'weight') or hasattr(decoder.timbre_norm, 'bias'):
        trainable_modules.append(decoder.timbre_norm)
    
    for module in trainable_modules:
        for param in module.parameters():
            param.requires_grad = True
    
    # 3. 强制将提取器设为 eval 模式 (关闭 Dropout 等随机性，保证提取稳定)
    #    注意：decoder.train() 会把所有子模块设为 train，所以这里要手动覆盖
    decoder.eval()
    # 只把训练模块设为 train
    for module in trainable_modules:
        module.train()
    
    # 4. 打印确认
    if is_main_process:
        trainable_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in decoder.parameters())
        print(f"🔒 Parameters Frozen! Trainable: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M")
        print(f"   - Frozen: timbre_encoder (extractor), quantizer, predictors")
        print(f"   - Trainable: model, timbre_linear, timbre_norm (generator)")
    # ===================================================================
    
    # 使用 DDP 包装 Decoder（如果启用多卡）
    decoder_model = decoder  # 保存原始 decoder 引用
    if use_ddp and world_size > 1:
        # FACodec Decoder 在 vq/非 vq 分支下有未使用的参数，启用 find_unused_parameters 避免 DDP 报错
        decoder = DDP(
            decoder,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=True,
        )
        decoder_model = decoder.module  # DDP 包装后，通过 .module 访问原始模型
        # 更新 trainable_modules 引用到 DDP 包装后的模块
        trainable_modules = [decoder_model.model, decoder_model.timbre_linear]
        if hasattr(decoder_model.timbre_norm, 'weight') or hasattr(decoder_model.timbre_norm, 'bias'):
            trainable_modules.append(decoder_model.timbre_norm)
        if is_main_process:
            print("Decoder wrapped with DDP")
    
    if is_main_process:
        print("Models loaded successfully!")
    
    # 工具
    watermarker = SVDWatermarker(step_size=0.15, device=device, min_norm_bound=0.05)
    attacker = SimulatedAttack(sample_rate=16000).to(device)
    
    # 3. 优化器 (只优化 requires_grad=True 的参数)
    # decoder_model 已经在上面定义（DDP 包装后通过 .module 访问）
    # 过滤出需要梯度的参数
    optimizer_params = [p for p in decoder_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optimizer_params, lr=1e-4)
    
    if is_main_process:
        print(f"Optimizer initialized with {len(optimizer_params)} parameter groups")
    criterion_rec = ReconstructionLoss().to(device)
    
    # 4. 数据
    NUM_WORKERS = min(4, os.cpu_count() or 4)  # 多卡时减少 workers
    train_dataset = AudioDataset(TRAIN_CSVS, sample_rate=16000, max_len=32000)
    val_dataset = AudioDataset(VAL_CSVS, sample_rate=16000, max_len=32000)
    
    # 使用 DistributedSampler（如果启用 DDP）
    if use_ddp and world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False
        )
        shuffle_train = False  # sampler 已经处理 shuffle
    else:
        train_sampler = None
        val_sampler = None
        shuffle_train = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True  # 确保每个进程的 batch 数量一致
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        sampler=val_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )
    
    if is_main_process:
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        print(f"Train batches per process: {len(train_loader)}, Val batches per process: {len(val_loader)}")
    
    # 5. 训练
    if is_main_process:
        print("\n" + "="*70)
        print("Start Robust Finetuning (Entanglement Training) with L2 Norms...")
        print(f"Using {world_size} GPU(s) with {'DDP' if use_ddp and world_size > 1 else 'Single GPU'}")
        print("="*70 + "\n")
    
    epochs = 100
    lambda_wm = 1.0  # 水印损失权重
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # 设置 epoch（用于 DistributedSampler）
        if use_ddp and world_size > 1:
            train_sampler.set_epoch(epoch)
        
        # 训练阶段
        # 注意：只将可训练模块设为 train，保持提取器为 eval
        decoder_model.eval()  # 先设为 eval（确保提取器冻结）
        for module in trainable_modules:
            module.train()  # 只将生成器模块设为 train
        if is_main_process:
            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        else:
            loop = train_loader
        
        epoch_train_loss_rec = 0.0
        epoch_train_loss_wm = 0.0
        epoch_train_acc = 0.0
        epoch_train_batches = 0

        # 动态调整水印权重：前3轮权重为0，专注恢复音质；之后慢慢增加
        if epoch < 3:
            current_lambda_wm = 0.0
        else:
            current_lambda_wm = min(lambda_wm, (epoch - 3) * 0.2)
            
        # if is_main_process:
        #     print(f"Epoch {epoch+1} | Attack: {attack_strength:.2f} | Lambda WM: {current_lambda_wm:.2f}")
        if is_main_process:
            print(f"Epoch {epoch+1} | Lambda WM: {current_lambda_wm:.2f}")
        
        for wav in loop:
            wav = wav.to(device)
            B = wav.shape[0]
            
            # --- Step 1: 提取原始特征 ---
            with torch.no_grad():
                enc_out = encoder(wav)  # (B, 256, T')
                # FACodec V1 接口: decoder(x, eval_vq, vq)
                vq_post_emb, vq_id, _, quantized, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)
            
            # --- Step 2: 注入水印 (使用新的 watermarker) ---
            # 分解
            _, o_matrix = decomp_model(spk_emb_orig)
            
            # 随机生成 Bits
            bits = torch.randint(0, 2, (B, 8)).to(device).float()
            
            # 嵌入 (返回的是 target_norms 而不是 sigmas)
            with torch.no_grad():
                # [Fix] 这里的 target_norms 对应每个 Head 的 L2 范数
                o_matrix_wm, target_norms = watermarker.embed(o_matrix, bits)
                
                # 重构 S_wm
                s_wm = torch.einsum('bhn,hnd->bhd', o_matrix_wm, decomp_model.tokens).reshape(B, -1)
            
            # --- Step 3: Decoder 生成 ---
            # 强制使用 s_wm 生成音频
            # 注意：使用 decoder_model 而不是 decoder（DDP 包装后需要通过 .module 访问）
            recon_wav = decoder_model.inference(vq_post_emb, s_wm)

            # if is_main_process and epoch % 2 ==0:
            #     print(f"DEBUG: recon_wav.requires_grad = {recon_wav.requires_grad}")
            #     if not recon_wav.requires_grad:
            #         raise RuntimeError("Error: inference method returns tensor without gradients! Training cannot proceed.")
            # --- Step 4: 模拟攻击 ---
            # attacked_wav = attacker(recon_wav, strength=0.8)
            attacked_wav = recon_wav
            
            # --- Step 5: 重新提取与 Loss ---
            # 梯度回传路径: decoder -> recon_wav -> attacker -> encoder -> decoder(vq=True) -> o_matrix_rec -> pred_norms
            # 使用完整的 FACodec 重编码流程提取 spk_emb（与训练开始时一致）
            # out_dict = decoder(
            #     enc_out,
            #     eval_vq=False,
            #     vq=False,
            #     quantized=quantized_buf,
            #     speaker_embedding=s_wm
            # )
            # recon_wav = out_dict["audio"]  # (B, 1, T)
            
            # --- Step 4: 模拟攻击 ---
            # attacked_wav = attacker(recon_wav, strength=0.8)
            attacked_wav = recon_wav
            
            # --- Step 5: 重新提取与 Loss ---
            # 梯度回传路径: decoder -> recon_wav -> attacker -> encoder -> decoder(vq=True) -> o_matrix_rec -> pred_norms
            # 使用完整的 FACodec 重编码流程提取 spk_emb（与训练开始时一致）
            enc_out_att = encoder(attacked_wav)
            _, _, _, _, spk_emb_rec = decoder(enc_out_att, eval_vq=False, vq=True)
            
            # 分解 Rec Embedding
            _, o_matrix_rec = decomp_model(spk_emb_rec)
            
            # [Fix] 关键修改：直接计算 L2 范数，而不是 SVD
            # o_matrix_rec: (B, H, N) -> Norm on dim=-1 -> (B, H)
            pred_norms = torch.norm(o_matrix_rec, p=2, dim=-1)
            
            # Loss 计算
            loss_wm = robust_watermark_loss(pred_norms, target_norms, step_size=watermarker.step_size)
            loss_rec = criterion_rec(recon_wav, wav)
            # 训练中计算水印 bit accuracy（提取自 pred_norms）
            extracted_bits = torch.floor(pred_norms / watermarker.step_size).long() % 2
            bits_int = bits.long()
            acc = (extracted_bits == bits_int).float().mean().item()
            
            total_loss = loss_rec + current_lambda_wm * loss_wm
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            epoch_train_loss_rec += loss_rec.item()
            epoch_train_loss_wm += loss_wm.item()
            epoch_train_acc += acc
            epoch_train_batches += 1
            avg_norm_val = pred_norms.mean().item()
            if is_main_process:
                loop.set_postfix(loss_rec=loss_rec.item(), loss_wm=loss_wm.item(), acc=acc, norm=f"{avg_norm_val:.3f}")
        
        # 聚合所有进程的损失（DDP）
        if use_ddp and world_size > 1:
            # 使用 all_reduce 聚合损失
            train_loss_rec_tensor = torch.tensor(epoch_train_loss_rec / max(len(train_loader), 1), device=device)
            train_loss_wm_tensor = torch.tensor(epoch_train_loss_wm / max(len(train_loader), 1), device=device)
            train_acc_tensor = torch.tensor(epoch_train_acc / max(epoch_train_batches, 1), device=device)
            dist.all_reduce(train_loss_rec_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_loss_wm_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(train_acc_tensor, op=dist.ReduceOp.SUM)
            avg_train_loss_rec = (train_loss_rec_tensor / world_size).item()
            avg_train_loss_wm = (train_loss_wm_tensor / world_size).item()
            avg_train_acc = (train_acc_tensor / world_size).item()
        else:
            avg_train_loss_rec = epoch_train_loss_rec / max(len(train_loader), 1)
            avg_train_loss_wm = epoch_train_loss_wm / max(len(train_loader), 1)
            avg_train_acc = epoch_train_acc / max(epoch_train_batches, 1)
        
        if is_main_process:
            print(f"Epoch {epoch+1} Train - Loss_rec: {avg_train_loss_rec:.6f}, Loss_wm: {avg_train_loss_wm:.6f}, Acc: {avg_train_acc:.4f}")
        
        # 验证阶段
        decoder_model.eval()
        val_loss_rec = 0.0
        val_loss_wm = 0.0
        val_acc = 0.0
        val_batches = 0
        with torch.no_grad():
            if is_main_process:
                val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            else:
                val_loop = val_loader
            
            for wav in val_loop:
                wav = wav.to(device)
                B = wav.shape[0]
                
                # 提取特征
                enc_out = encoder(wav)
                vq_post_emb, vq_id, _, quantized, spk_emb_orig = decoder(enc_out, eval_vq=False, vq=True)
                
                # 分解与注入水印
                _, o_matrix = decomp_model(spk_emb_orig)
                bits = torch.randint(0, 2, (B, 8)).to(device).float()
                o_matrix_wm, target_norms = watermarker.embed(o_matrix, bits)
                s_wm = torch.einsum('bhn,hnd->bhd', o_matrix_wm, decomp_model.tokens).reshape(B, -1)
                
                # 解码
                # 注意：使用 decoder_model 而不是 decoder（DDP 包装后需要通过 .module 访问）
                recon_wav = decoder_model.inference(vq_post_emb, s_wm)
                # out_dict = decoder(
                #     enc_out,
                #     eval_vq=False,
                #     vq=False,
                #     quantized=quantized_buf,
                #     speaker_embedding=s_wm
                # )
                # recon_wav = out_dict["audio"]
                
                # 模拟攻击
                # attacked_wav = attacker(recon_wav, strength=0.8)
                attacked_wav = recon_wav
                
                # 重新提取（使用完整的 FACodec 重编码流程）
                enc_out_att = encoder(attacked_wav)
                _, _, _, _, spk_emb_rec = decoder(enc_out_att, eval_vq=False, vq=True)
                _, o_matrix_rec = decomp_model(spk_emb_rec)
                
                # [Fix] 验证阶段同样使用 L2 Norm
                pred_norms = torch.norm(o_matrix_rec, p=2, dim=-1)
                
                # Loss
                loss_wm = robust_watermark_loss(pred_norms, target_norms, step_size=watermarker.step_size)
                loss_rec = criterion_rec(recon_wav, wav)
                # 验证 bit accuracy
                extracted_bits = torch.floor(pred_norms / watermarker.step_size).long() % 2
                bits_int = bits.long()
                acc = (extracted_bits == bits_int).float().mean().item()
                
                val_loss_rec += loss_rec.item()
                val_loss_wm += loss_wm.item()
                val_acc += acc
                val_batches += 1
        
        # 聚合验证损失（DDP）
        if use_ddp and world_size > 1:
            val_loss_rec_tensor = torch.tensor(val_loss_rec / max(len(val_loader), 1), device=device)
            val_loss_wm_tensor = torch.tensor(val_loss_wm / max(len(val_loader), 1), device=device)
            val_acc_tensor = torch.tensor(val_acc / max(val_batches, 1), device=device)
            dist.all_reduce(val_loss_rec_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_loss_wm_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_acc_tensor, op=dist.ReduceOp.SUM)
            avg_val_loss_rec = (val_loss_rec_tensor / world_size).item()
            avg_val_loss_wm = (val_loss_wm_tensor / world_size).item()
            avg_val_acc = (val_acc_tensor / world_size).item()
        else:
            avg_val_loss_rec = val_loss_rec / max(len(val_loader), 1)
            avg_val_loss_wm = val_loss_wm / max(len(val_loader), 1)
            avg_val_acc = val_acc / max(val_batches, 1)
        
        total_val_loss = avg_val_loss_rec + current_lambda_wm * avg_val_loss_wm
        
        if is_main_process:
            print(f"Epoch {epoch+1} Val   - Loss_rec: {avg_val_loss_rec:.6f}, Loss_wm: {avg_val_loss_wm:.6f}, Acc: {avg_val_acc:.4f}, Total: {total_val_loss:.6f}")
        
        # 保存 checkpoint（只在主进程）
        if is_main_process:
            if (epoch + 1) % 5 == 0:
                # 保存时需要使用 decoder_model（去掉 DDP 包装）
                torch.save(decoder_model.state_dict(), f"{CKPT_DIR}/finetuned_decoder_epoch{epoch+1}.pth")
                print(f"Saved checkpoint to {CKPT_DIR}/finetuned_decoder_epoch{epoch+1}.pth")
            
            # 保存 best
            if total_val_loss < best_val_loss:
                best_val_loss = total_val_loss
                torch.save(decoder_model.state_dict(), f"{CKPT_DIR}/finetuned_decoder_best.pth")
                print(f"New best model saved! (val_loss: {best_val_loss:.6f})")
            
            print()
    
    # 清理分布式训练环境
    if use_ddp and world_size > 1:
        cleanup_distributed()


def main():
    """主入口函数，支持单卡和多卡训练"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tune FACodec Decoder with Watermarking')
    parser.add_argument('--gpus', type=int, default=None, help='Number of GPUs to use (None = auto-detect)')
    parser.add_argument('--use_ddp', action='store_true', help='Use DistributedDataParallel')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    parser.add_argument('--resume_path', type=str, default=None, help='Path to decoder checkpoint to resume')
    args = parser.parse_args()
    
    # 检测可用 GPU 数量
    if args.gpus is None:
        world_size = torch.cuda.device_count()
    else:
        world_size = args.gpus
    
    if world_size == 0:
        print("No CUDA devices available, using CPU")
        world_size = 1
        use_ddp = False
    elif world_size == 1:
        # 单卡训练
        use_ddp = False
        main_worker(rank=0, world_size=1, use_ddp=False, resume_path=args.resume_path)
    else:
        # 多卡训练
        use_ddp = args.use_ddp if args.use_ddp else True
        
        if use_ddp:
            # 使用 torch.multiprocessing 启动多个进程
            import torch.multiprocessing as mp
            mp.spawn(
                main_worker,
                args=(world_size, use_ddp, args.resume_path),
                nprocs=world_size,
                join=True
            )
        else:
            # 单进程多卡（DataParallel，不推荐但更简单）
            print(f"Using DataParallel with {world_size} GPUs")
            main_worker(rank=0, world_size=world_size, use_ddp=False, resume_path=args.resume_path)

if __name__ == "__main__":
    # 设置 multiprocessing start method
    import torch.multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # 已经设置过了
    
    main()