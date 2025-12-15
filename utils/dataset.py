import csv
import glob
import os
import random
from typing import Iterable, List

import librosa
import torch
import torch.utils.data

class AudioDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_sources: Iterable[str],
        sample_rate: int = 16000,
        max_len: int = 32000,
        path_field: str = "path",
    ):
        """
        简单的数据加载器，支持：
        - 目录（递归搜集 .wav）
        - CSV 文件（包含音频路径列）
        Args:
            data_sources: 目录或 csv 路径列表
            sample_rate: 重采样采样率
            max_len: 采样点长度（用于裁剪/填充）
            path_field: CSV 中音频路径列名，若不存在则使用第一列
        """
        self.sample_rate = sample_rate
        self.max_len = max_len  # 2 秒片段，便于 batch 训练
        self.files: List[str] = []

        for src in data_sources:
            if src.lower().endswith(".csv"):
                self.files.extend(self._read_csv(src, path_field))
            else:
                self.files.extend(glob.glob(os.path.join(src, "**/*.wav"), recursive=True))

        if len(self.files) == 0:
            print(f"Warning: No wav files found in {data_sources}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        try:
            # Load audio
            wav, _ = librosa.load(file_path, sr=self.sample_rate)
            wav = torch.from_numpy(wav).float()
            
            # Pad or Crop
            if wav.shape[0] < self.max_len:
                wav = torch.nn.functional.pad(wav, (0, self.max_len - wav.shape[0]))
            else:
                start = random.randint(0, wav.shape[0] - self.max_len)
                wav = wav[start : start + self.max_len]
                
            return wav.unsqueeze(0) # (1, T)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return torch.zeros(1, self.max_len)

    @staticmethod
    def _read_csv(csv_path: str, path_field: str) -> List[str]:
        paths: List[str] = []
        try:
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                # 如果包含标题行且有指定字段
                if reader.fieldnames:
                    if path_field in reader.fieldnames:
                        for row in reader:
                            if row.get(path_field):
                                paths.append(row[path_field])
                        return paths
                    # 若无指定字段，退化为使用首列
                    first = reader.fieldnames[0]
                    for row in reader:
                        if row.get(first):
                            paths.append(row[first])
                    return paths
        except Exception:
            # 回退到简单逐行读取（支持无表头 csv）
            with open(csv_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        paths.append(line.split(",")[0])
        return paths