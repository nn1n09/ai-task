"""
배경 교체 테스트: 모델이 '잎'을 보고 판단하는지, '배경(촬영 조건)'에 기대는지 직접 확인
(Grad-CAM은 '어디를 봤을까'의 추정이고, 이건 배경을 실제로 바꿔서 결과가 바뀌는지 보는 실험)

조건 (PlantVillage segmented 이미지로 잎/배경을 나눔, 회색 = ImageNet 평균색)
  1) 원본
  2) 잎만 남김    : 배경을 회색으로 → 성능이 유지되면 배경 없이도 판단 가능
  3) 배경만 남김  : 잎을 회색으로 지움(경계 약간 넓게) → 무작위(1/38≈2.6%)보다 훨씬 높으면
                    배경에 정답 정보가 있고 모델이 그걸 씀 (Noyan 2022의 배경 편향 실험과 같은 생각)
  4) 배경 바꿔치기: A 사진의 잎 + 다른 클래스 B 사진의 배경
                    → 예측이 A(잎)를 따르면 잎 기반, B(배경)를 따르면 배경 기반

사용법:
  python bg_test.py                 # checkpoints/ 의 data_leaf 모델 전부, test 3000장 표본
  python bg_test.py --n 0           # test 전체 (segmented 있는 사진)
  python bg_test.py --ckpt checkpoints/effnet_b0_data_leaf_best.pt
  python bg_test.py --split valid   # 모델 선택용 (test를 보지 않고 고르기)
출력: results/bg_test_<split>_summary.csv, results/bg_test_<split>_examples.png
"""
import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from evaluate import build_from_state, get_device, load_checkpoint

try:
    from sklearn.metrics import f1_score
except ImportError:
    raise SystemExit("scikit-learn이 필요합니다:  python -m pip install scikit-learn")

ROOT = Path(__file__).resolve().parent
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # pre.py와 같은 값
GRAY = np.array(MEAN) * 255                                  # 정규화하면 0이 되는 '중립' 색
CONDS = ["원본", "잎만 남김", "배경만 남김", "배경 바꿔치기"]

crop = T.Compose([T.Resize(256), T.CenterCrop(224)])
crop_mask = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224)])
to_tensor = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def build_seg_index():
    raw = ROOT / "data" / "raw"
    seg = next((p for p in raw.rglob("segmented") if p.is_dir()), None) if raw.exists() else None
    idx = {}
    if seg:
        for p in seg.rglob("*"):
            if p.is_file():
                idx[(p.parent.name, re.sub(r"_final_masked$", "", p.stem, flags=re.I).lower())] = p
    return idx


def load(item, dilate=0):
    img = np.asarray(crop(Image.open(item["img"]).convert("RGB"))).astype(np.float32)
    m = crop_mask(Image.open(item["seg"]).convert("L"))
    if dilate:
        m = m.point(lambda v: 255 if v > 20 else 0).filter(ImageFilter.MaxFilter(dilate))
    mask = (np.asarray(m) > 20)[..., None]
    return img, mask


def compose(cond, a, b=None):
    """a, b: 항목(dict). 반환: 0~255 float 이미지 (224,224,3)"""
    if cond == "원본":
        return load(a)[0]
    if cond == "잎만 남김":
        img, m = load(a)
        return img * m + GRAY * ~m
    if cond == "배경만 남김":
        img, m = load(a, dilate=9)   # 잎 경계가 새어 나오지 않도록 잎 영역을 넓혀서 지움
        return img * ~m + GRAY * m
    if cond == "배경 바꿔치기":
        ia, ma = load(a)
        ib, mb = load(b, dilate=9)
        bg = ib * ~mb + GRAY * mb    # B의 잎 자리는 회색으로
        return ia * ma + bg * ~ma
    raise ValueError(cond)


class CondDS(Dataset):
    def __init__(self, items, cond, partners):
        self.items, self.cond, self.partners = items, cond, partners

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        b = self.items[self.partners[i]] if self.cond == "배경 바꿔치기" else None
        img = compose(self.cond, self.items[i], b)
        return to_tensor(Image.fromarray(img.clip(0, 255).astype(np.uint8))), i


@torch.no_grad()
def predict(model, ds, device, bs, workers):
    model.eval()
    preds = np.zeros(len(ds), dtype=int)
    for x, idx in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        preds[idx.numpy()] = model(x.to(device)).argmax(1).cpu().numpy()
    return preds


def crop_of(c):
    return c.split("___")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", help="평가할 가중치 (생략 시 checkpoints/ 의 data_leaf 모델 전부)")
    ap.add_argument("--data-dir", default="data_leaf")
    ap.add_argument("--split", default="test", choices=["valid", "test"],
                    help="어느 데이터로 잴지. 견고성으로 모델을 고를 때는 valid (test는 마지막 보고용)")
    ap.add_argument("--n", type=int, default=3000, help="표본 수 (0 = 전부)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    test_dir = ROOT / args.data_dir / args.split
    classes = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    cidx = {c: i for i, c in enumerate(classes)}
    seg_idx = build_seg_index()
    if not seg_idx:
        raise SystemExit("data/raw 아래에 segmented 폴더가 없습니다. 잎/배경을 나눌 수 없어 이 테스트를 할 수 없습니다.")

    all_items, missing = [], 0
    for c in classes:
        for p in sorted((test_dir / c).iterdir()):
            if p.name.startswith("."):
                continue
            s = seg_idx.get((c, p.stem.lower()))
            if s is None:
                missing += 1
                continue
            all_items.append(dict(img=p, seg=s, cls=c, y=cidx[c]))
    rng = random.Random(args.seed)
    items = rng.sample(all_items, args.n) if 0 < args.n < len(all_items) else all_items
    y = np.array([it["y"] for it in items])
    # 바꿔치기 상대: 다른 클래스의 사진
    partners = []
    for it in items:
        j = rng.randrange(len(items))
        while items[j]["cls"] == it["cls"]:
            j = rng.randrange(len(items))
        partners.append(j)
    yb = np.array([items[j]["y"] for j in partners])
    major = Counter(y).most_common(1)[0][1] / len(y)
    print(f"{args.split} 중 segmented 있는 사진 {len(all_items)}장 (없음 {missing}장) → 표본 {len(items)}장")
    print(f"비교 기준: 무작위 {1 / len(classes):.1%} | 가장 많은 클래스만 찍기 {major:.1%}\n")

    ckpts = [Path(c) for c in args.ckpt] if args.ckpt else sorted(
        p for p in (ROOT / "checkpoints").glob(f"*{Path(args.data_dir).name}*_best.pt") if "_smoke" not in p.name)
    if not ckpts:
        raise SystemExit("평가할 가중치가 없습니다.")
    device = get_device()
    rows = []
    for ck in ckpts:
        name = ck.name.replace("_best.pt", "")
        state, meta = load_checkpoint(ck)
        model, arch = build_from_state(state, meta.get("arch"), len(classes))
        model.to(device)
        print(f"■ {name} ({arch})")
        for cond in CONDS:
            p = predict(model, CondDS(items, cond, partners), device, args.batch_size, args.workers)
            acc = float((p == y).mean())
            f1 = float(f1_score(y, p, average="macro", zero_division=0))
            crop_acc = float(np.mean([crop_of(classes[a]) == crop_of(classes[b]) for a, b in zip(p, y)]))
            row = dict(model=name, split=args.split, condition=cond, n=len(y), acc=acc, macro_f1=f1, crop_acc=crop_acc)
            line = f"  {cond:8s}  정확도 {acc:6.1%} | macro-F1 {f1:.3f} | 작물만 맞힘 {crop_acc:6.1%}"
            if cond == "배경 바꿔치기":
                follow_leaf, follow_bg = float((p == y).mean()), float((p == yb).mean())
                row.update(follow_leaf=follow_leaf, follow_bg=follow_bg)
                line = (f"  {cond:8s}  잎(A) 클래스로 예측 {follow_leaf:6.1%} | 배경(B) 클래스로 예측 {follow_bg:6.1%}"
                        f" | 그 외 {1 - follow_leaf - follow_bg:6.1%}")
            print(line)
            rows.append(row)
        print()

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(ROOT / "results" / f"bg_test_{args.split}_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # 조건이 의도대로 만들어졌는지 눈으로 확인할 예시 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fn in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if any(f.name == fn for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fn
            break
    k = min(4, len(items))
    fig, axes = plt.subplots(k, 4, figsize=(9, 2.4 * k), squeeze=False)
    for r_i, i in enumerate(rng.sample(range(len(items)), k)):
        for c_i, cond in enumerate(CONDS):
            img = compose(cond, items[i], items[partners[i]])
            ax = axes[r_i][c_i]
            ax.imshow(img.clip(0, 255).astype(np.uint8))
            ax.axis("off")
            if r_i == 0:
                ax.set_title(cond, fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"bg_test_{args.split}_examples.png", dpi=130)
    print(f"저장: results/bg_test_{args.split}_summary.csv, results/bg_test_{args.split}_examples.png (조건 예시 — 먼저 눈으로 확인)")
    print("\n해석 기준")
    print("  - '잎만 남김'이 원본과 비슷 → 배경 없이도 잎으로 판단 가능")
    print("  - '배경만 남김'이 무작위·최다 클래스 기준보다 훨씬 높음 → 배경에 정답 단서가 있고 모델이 그걸 씀")
    print("  - '바꿔치기'에서 잎(A)을 따르는 비율이 높을수록 잎 기반, 배경(B) 비율이 높을수록 배경 기반")
    print("  ※ 회색 배경은 학습 때 본 적 없는 조건이라, 성능이 조금 떨어지는 것만으로 배경 의존이라 단정하면 안 됨")


if __name__ == "__main__":
    main()