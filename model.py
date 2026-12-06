import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T
import torchvision.models as models
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F_t

HERE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = HERE / "emotion_resnet18_best.pth"

# 학습 시 class_mapping.json과 같은 순서입니다.
CLASSES = ("angry", "fear", "happy", "neutral", "sad")

SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 512
HOP_LENGTH = 256
IMG_SIZE = 224


def build_model(num_classes=len(CLASSES)):
    """torchvision ResNet-18의 마지막 층만 감정 수에 맞게 바꾼 구조."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class Preprocessor:
    """waveform → 멜 스펙트로그램(dB) → 224×224 3채널, 샘플별 정규화."""

    def __init__(self):
        self.mel_transform = T.MelSpectrogram(sample_rate=SAMPLE_RATE, n_fft=N_FFT,
                                              hop_length=HOP_LENGTH, n_mels=N_MELS)
        self.db_transform = T.AmplitudeToDB()

    def __call__(self, waveform):
        waveform = torch.as_tensor(waveform, dtype=torch.float32).unsqueeze(0)
        mel = self.db_transform(self.mel_transform(waveform)).squeeze(0)
        # 시간축: 길면 가운데 224 프레임, 짧으면 뒤를 0으로 채움
        if mel.shape[1] >= IMG_SIZE:
            start = (mel.shape[1] - IMG_SIZE) // 2
            mel = mel[:, start:start + IMG_SIZE]
        else:
            mel = nn.functional.pad(mel, (0, IMG_SIZE - mel.shape[1]))
        mel_img = F_t.resize(mel.unsqueeze(0), [IMG_SIZE, IMG_SIZE],
                             interpolation=InterpolationMode.BILINEAR).squeeze(0)
        mel_rgb = mel_img.repeat(3, 1, 1)
        mean = mel_rgb.mean(dim=(1, 2), keepdim=True)
        std = mel_rgb.std(dim=(1, 2), keepdim=True) + 1e-8
        return (mel_rgb - mean) / std


class EmotionClassifier:
    def __init__(self, weights=DEFAULT_WEIGHTS, device="cpu"):
        self.device = torch.device(device)
        self.model = build_model()
        state = torch.load(weights, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.preprocess = Preprocessor()

    @torch.no_grad()
    def predict_waveform(self, waveform, sr=SAMPLE_RATE):
        """모노 float 배열을 받아 감정과 확률을 돌려줍니다."""
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = librosa.to_mono(waveform)
        if sr != SAMPLE_RATE:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=SAMPLE_RATE)
        inputs = self.preprocess(waveform).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(inputs), dim=1)[0].cpu().tolist()
        best = int(np.argmax(probs))
        return {"emotion": CLASSES[best], "confidence": probs[best],
                "probabilities": dict(zip(CLASSES, probs))}

    def predict(self, wav_path):
        waveform, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        return self.predict_waveform(waveform)


def main():
    parser = argparse.ArgumentParser(description="WAV 파일의 감정 분류")
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    clf = EmotionClassifier(args.weights, args.device)
    for path in args.wav:
        print(path.name, json.dumps(clf.predict(path), ensure_ascii=False))


if __name__ == "__main__":
    main()
