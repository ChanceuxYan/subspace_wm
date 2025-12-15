import sys
import os
import torch
import librosa
import soundfile as sf
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ns3_codec import FACodecEncoderV2, FACodecDecoderV2
from modules.decomposition import MatrixDecomposition
from modules.watermarker import SVDWatermarker
from modules.attack import SimulatedAttack

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    CKPT_DIR = "./ckpts"
    INPUT_WAV = "./data/test/input.wav" # 准备一个测试音频
    OUTPUT_WAV = "./output/watermarked.wav"
    os.makedirs("./output", exist_ok=True)
    
    # 1. 加载所有模型
    print("Loading models...")
    encoder = FACodecEncoderV2(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256).to(device).eval()
    encoder.load_state_dict(torch.load(f"{CKPT_DIR}/ns3_facodec_encoder_v2.bin", map_location=device))
    
    decoder = FACodecDecoderV2(
        in_channels=256, upsample_initial_channel=1024, ngf=32, up_ratios=[5, 5, 4, 2],
        vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3, vq_dim=256, codebook_dim=8,
        codebook_size_prosody=10, codebook_size_content=10, codebook_size_residual=10,
        use_gr_x_timbre=True, use_gr_residual_f0=True, use_gr_residual_phone=True
    ).to(device).eval()
    # 加载微调后的 Decoder
    # decoder.load_state_dict(torch.load(f"{CKPT_DIR}/finetuned_decoder_epoch20.bin", map_location=device))
    decoder.load_state_dict(torch.load(f"{CKPT_DIR}/ns3_facodec_decoder_v2.bin", map_location=device)) # 测试用原版
    
    decomp_model = MatrixDecomposition(input_dim=256).to(device).eval()
    decomp_model.load_state_dict(torch.load(f"{CKPT_DIR}/decomposition_basis.pth", map_location=device))
    
    watermarker = SVDWatermarker(step_size=0.5, device=device)
    attacker = SimulatedAttack(sample_rate=16000).to(device)
    
    # 2. 准备数据
    wav, sr = librosa.load(INPUT_WAV, sr=16000)
    wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(device)
    
    # 3. 嵌入流程
    print("Embedding Watermark...")
    with torch.no_grad():
        # A. 提取特征
        enc_out = encoder(wav_tensor)
        prosody = encoder.get_prosody_feature(wav_tensor)
        _, _, _, quantized_buf, spk_emb_orig = decoder(enc_out, prosody, vq=True)
        
        # B. 准备 Watermark Bits (例如全1)
        target_bits = torch.ones(1, 8).to(device).float()
        print(f"Target Bits: {target_bits.cpu().numpy()}")
        
        # C. 分解与注入
        _, o_matrix = decomp_model(spk_emb_orig)
        o_matrix_wm, _ = watermarker.embed(o_matrix, target_bits)
        s_wm = torch.einsum('bhn,hnd->bhd', o_matrix_wm, decomp_model.tokens).reshape(1, -1)
        
        # D. 生成音频
        out_dict = decoder(vq=False, quantized=quantized_buf, speaker_embedding=s_wm)
        wm_wav = out_dict["audio"]
        
        # E. 保存
        sf.write(OUTPUT_WAV, wm_wav.squeeze().cpu().numpy(), 16000)
        
    # 4. 攻击与提取流程
    print("Simulating Attack and Extracting...")
    with torch.no_grad():
        # F. 模拟攻击 (例如加噪)
        # attacked_wav = attacker(wm_wav, strength=1.0)
        attacked_wav = wm_wav # 先测无攻击
        
        # G. 提取
        enc_out_rec = encoder(attacked_wav)
        spk_emb_rec = torch.mean(enc_out_rec, dim=2)
        _, o_matrix_rec = decomp_model(spk_emb_rec)
        
        # H. 解码
        extracted_bits, sigmas = watermarker.extract(o_matrix_rec)
        print(f"Extracted Bits: {extracted_bits.cpu().numpy()}")
        print(f"Rec Sigmas: {sigmas.cpu().numpy()}")
        
        # 计算准确率
        acc = (extracted_bits == target_bits).float().mean().item()
        print(f"Bit Accuracy: {acc * 100:.2f}%")

if __name__ == "__main__":
    main()