"""
PlantVillage 전처리 & DataLoader
- 증강(회전/반전/밝기 등): train 에만 적용
- 리사이즈 + 정규화: train / valid / test 모두 동일하게 적용 (안 하면 모델 입력 형식이 달라져 평가가 깨짐)
- 디스크의 원본 이미지는 건드리지 않고, 학습 중에 실시간(on-the-fly)으로 변환

- 배경 교체 증강(선택): 환경변수 BG_AUG=0.5 처럼 확률을 주면, train 사진의 배경을
  무작위 색·그라데이션·얼룩 무늬로 바꿔서 학습 (잎 경계는 PlantVillage segmented 이미지로 구함)
  → 배경이 달라져도 흔들리지 않게(배경 변화 견고성) 학습. valid/test에는 적용하지 않음.

사용법:
    python pre.py                  # 점검: 클래스 수/개수 확인 + 증강 샘플 이미지(augment_preview.png) 저장
    BG_AUG=0.5 python pre.py --data-dir data_leaf   # 배경 교체 증강 예시까지 확인
    from pre import get_loaders    # 학습 코드에서 불러 쓰기
"""
import os
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T

DATA_DIR = Path(__file__).resolve().parent / "data"
IMG_SIZE = 224
# ImageNet 사전학습 가중치(EfficientNet-B0, ResNet50)를 쓰므로 ImageNet 통계로 정규화
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ── train 전용: 증강 + 리사이즈 + 정규화 ──
train_tf = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),   # 리사이즈 + 무작위 확대/잘라내기
    T.RandomHorizontalFlip(),                          # 좌우 반전
    T.RandomVerticalFlip(),                            # 상하 반전 (잎은 방향이 정해져 있지 않음)
    T.RandomRotation(30),                              # ±30° 회전
    T.ColorJitter(brightness=0.25, contrast=0.2),      # 밝기/대비만 조절. hue(색조)는 질병 증상(황화·갈변)을 왜곡하므로 제외
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

# ── valid / test: 증강 없이 리사이즈 + 정규화만 (항상 같은 결과) ──
eval_tf = T.Compose([
    T.Resize(256),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def _random_background(h, w, rng):
    """무작위 배경: 단색 / 그라데이션 / 얼룩 무늬 중 하나 (PlantVillage 회색 배경과 다른 모습)"""
    kind = rng.choice(["solid", "gradient", "blotch"])
    c1 = np.array([rng.uniform(0, 255) for _ in range(3)])
    if kind == "solid":
        bg = np.broadcast_to(c1, (h, w, 3)).copy()
    elif kind == "gradient":
        c2 = np.array([rng.uniform(0, 255) for _ in range(3)])
        t = np.linspace(0, 1, w)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None, None]
        bg = np.broadcast_to(c1 * (1 - t) + c2 * t, (h, w, 3)).copy()
    else:
        s = rng.choice([4, 8, 16])
        small = np.array([[[rng.uniform(0, 255) for _ in range(3)] for _ in range(s)] for _ in range(s)], np.uint8)
        bg = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).astype(np.float32)
    nrng = np.random.default_rng(rng.getrandbits(32))  # 워커마다 다른 시드(파이썬 random 기반)
    noise = nrng.normal(0, 1, (h, w, 1)).astype(np.float32) * rng.uniform(0, 12)
    return np.clip(bg + noise, 0, 255)


class BgAugFolder(datasets.ImageFolder):
    """train용 ImageFolder. 확률 p로 배경을 무작위로 바꾼 뒤 기존 증강(train_tf)을 적용"""

    def __init__(self, root, transform, p, seg_root):
        super().__init__(root, transform=transform)
        self.p = p
        self.seg = {}
        for f in Path(seg_root).rglob("*"):
            if f.is_file():
                self.seg[(f.parent.name, re.sub(r"_final_masked$", "", f.stem, flags=re.I).lower())] = f
        found = sum((Path(s).parent.name, Path(s).stem.lower()) in self.seg for s, _ in self.samples)
        print(f"[배경 교체 증강] 확률 {p} | segmented 찾은 train 사진 {found}/{len(self.samples)}장 (없는 사진은 원본 그대로)")

    def __getitem__(self, i):
        path, y = self.samples[i]
        img = self.loader(path)
        seg = self.seg.get((Path(path).parent.name, Path(path).stem.lower()))
        if seg is not None and random.random() < self.p:
            m = Image.open(seg).convert("L").resize(img.size, Image.NEAREST)
            m = m.point(lambda v: 255 if v > 20 else 0).filter(ImageFilter.GaussianBlur(1))  # 경계를 살짝 부드럽게
            a = (np.asarray(m, np.float32) / 255)[..., None]
            bg = _random_background(img.size[1], img.size[0], random)
            img = Image.fromarray((np.asarray(img, np.float32) * a + bg * (1 - a)).astype(np.uint8))
        return self.transform(img), y


def _find_segmented():
    raw = Path(__file__).resolve().parent / "data" / "raw"
    return next((p for p in raw.rglob("segmented") if p.is_dir()), None) if raw.exists() else None


def get_datasets(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    bg_p = float(os.environ.get("BG_AUG", "0") or 0)
    if bg_p > 0:
        seg_root = _find_segmented()
        if seg_root is None:
            raise SystemExit("BG_AUG를 쓰려면 data/raw 아래에 segmented 폴더가 있어야 합니다.")
        train_ds = BgAugFolder(data_dir / "train", train_tf, bg_p, seg_root)
    else:
        train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    valid_ds = datasets.ImageFolder(data_dir / "valid", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)
    # 세 폴더의 클래스 순서가 같아야 라벨 번호가 일치함
    assert train_ds.classes == valid_ds.classes == test_ds.classes, "train/valid/test 클래스 폴더가 서로 다릅니다"
    return train_ds, valid_ds, test_ds


def class_weights(train_ds):
    """클래스 불균형 보정용 손실 가중치 (train 개수로만 계산 → 누수 없음).
    사용: nn.CrossEntropyLoss(weight=class_weights(train_ds).to(device))"""
    counts = Counter(train_ds.targets)
    n, k = len(train_ds), len(train_ds.classes)
    return torch.tensor([n / (k * counts[i]) for i in range(k)], dtype=torch.float)


def get_loaders(batch_size=32, num_workers=4, data_dir=DATA_DIR):
    train_ds, valid_ds, test_ds = get_datasets(data_dir)
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    valid_loader = DataLoader(valid_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, valid_loader, test_loader, train_ds.classes


if __name__ == "__main__":
    import argparse
    from torchvision.utils import save_image

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    a = ap.parse_args()
    train_ds, valid_ds, test_ds = get_datasets(Path(a.data_dir) if Path(a.data_dir).is_absolute() else Path(__file__).resolve().parent / a.data_dir)
    print(f"클래스 수: {len(train_ds.classes)}")
    print(f"이미지 수: train {len(train_ds)} | valid {len(valid_ds)} | test {len(test_ds)}")

    counts = Counter(train_ds.targets)
    lo, hi = min(counts, key=counts.get), max(counts, key=counts.get)
    print(f"train 최소 클래스: {train_ds.classes[lo]} ({counts[lo]}장)")
    print(f"train 최대 클래스: {train_ds.classes[hi]} ({counts[hi]}장)  → 불균형 {counts[hi] / counts[lo]:.1f}배")

    # 증강이 의도대로 되는지 눈으로 확인: 같은 이미지 1장을 8번 증강해서 저장
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    if isinstance(train_ds, BgAugFolder):  # 배경 교체가 보이도록 여러 사진에서 뽑음
        idx = random.Random(0).sample(range(len(train_ds)), 8)
        grid = [(train_ds[i][0] * std + mean).clamp(0, 1) for i in idx]
    else:
        path, _ = train_ds.samples[0]
        img = train_ds.loader(path)
        grid = [(train_tf(img) * std + mean).clamp(0, 1) for _ in range(8)]
    save_image(grid, "augment_preview.png", nrow=4)
    print("증강 예시 저장: augment_preview.png")

    x, y = next(iter(DataLoader(train_ds, batch_size=8, shuffle=True)))
    print(f"배치 형태: {tuple(x.shape)}  (배치, 채널, 높이, 너비)")