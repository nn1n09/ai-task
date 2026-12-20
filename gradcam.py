"""
Grad-CAM: 모델이 사진의 어디를 보고 판단했는지 시각화 (4차시: SHAP·특성 중요도 대신)

1) 혼동 사례 시각화
   evaluate.py가 만든 results/eval_<모델>_test_preds.csv 에서 아래 혼동 사례의 오답을 골라
   [원본 | 예측한 클래스의 근거 | 정답 클래스의 근거] 를 나란히 그림.
   비교용으로 같은 정답 클래스를 맞힌 사진도 1장씩 넣음.
     - 옥수수 Northern Leaf Blight ↔ 회색무늬병(Cercospora)
     - 감자 역병 ↔ 토마토 역병
     - 토마토 황화잎말림바이러스 → 오렌지 황룡병
     - 토마토 점박이응애 → Target Spot
2) 배경 의존 점검 (Noyan 2022의 배경 편향 문제)
   맞힌 test 사진을 무작위로 골라, Grad-CAM 강도가 잎 위에 얼마나 있는지 계산.
   잎 영역은 PlantVillage의 segmented(배경 제거) 이미지로 구함. 없으면 색으로 근사.

사용법:
  python gradcam.py                                        # EfficientNet-B0 (effnet_b0_data_leaf)
  python gradcam.py --model resnet50_data_leaf_wd0.05
출력: results/gradcam_<모델>_p1.png ..., results/gradcam_<모델>_cases.csv, results/gradcam_<모델>_background.csv
"""
import argparse
import csv
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager
from PIL import Image
from torchvision import transforms as T

from evaluate import build_from_state, get_device, load_checkpoint
from pre import eval_tf

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
HEAT = np.array([0xF4, 0x72, 0x30]) / 255.0   # 강조색 하나(주황)로 강도 표시 — 무지개색 대신
INK, MUTED = "#1f1f1f", "#6b6b6b"

GROUPS = [
    ("옥수수 NLB ↔ 회색무늬병",
     lambda t, p: t.startswith("Corn") and p.startswith("Corn")
     and {("Northern" in t), ("Cercospora" in t)} == {True, False}
     and {("Northern" in p), ("Cercospora" in p)} == {True, False}),
    ("감자 역병 ↔ 토마토 역병",
     lambda t, p: "Late_blight" in t and "Late_blight" in p and t.split("___")[0] != p.split("___")[0]),
    ("토마토 바이러스 → 오렌지 황룡병",
     lambda t, p: "Yellow_Leaf_Curl" in t and p.startswith("Orange")),
    ("토마토 점박이응애 → Target Spot",
     lambda t, p: "Spider_mites" in t and "Target_Spot" in p),
]

# 원본 사진에 eval_tf와 같은 자르기만 적용 (정규화 X) → 표시·마스크용
crop = T.Compose([T.Resize(256), T.CenterCrop(224)])
crop_mask = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224)])


def short(c):
    crop_name, state = c.split("___")
    crop_name = crop_name.split("_(")[0].replace(",_bell", "")
    return f"{crop_name} · {state.replace('_', ' ').strip()}"


def pct(v):
    return "계산 불가" if np.isnan(v) else f"{v:.0%}"


def target_layer(model, arch):
    return model.layer4[-1] if arch == "resnet50" else model.features[-1]


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.acts = o
        o.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, class_lists):
        """x: (B,3,224,224). class_lists: 이미지마다 CAM을 구할 클래스 목록. 반환: [[cam(224x224), ...], ...], logits"""
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        n_cls = max(len(c) for c in class_lists)
        cams = [[None] * len(c) for c in class_lists]
        for k in range(n_cls):
            sel = [(i, c[k]) for i, c in enumerate(class_lists) if k < len(c)]
            score = sum(out[i, c] for i, c in sel)
            self.grads = None
            score.backward(retain_graph=k < n_cls - 1)
            w = self.grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * self.acts).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            for i, _ in sel:
                c_ = cam[i].detach().cpu().numpy()
                cams[i][k] = c_ / (c_.max() + 1e-8)
        return cams, out.detach().cpu()


def build_seg_index(root):
    seg = next((p for p in (root / "data" / "raw").rglob("segmented") if p.is_dir()), None) \
        if (root / "data" / "raw").exists() else None
    idx = {}
    if seg:
        for p in seg.rglob("*"):
            if p.is_file():
                stem = re.sub(r"_final_masked$", "", p.stem, flags=re.I).lower()
                idx[(p.parent.name, stem)] = p
    return idx


def leaf_mask(img_path, cls, seg_idx):
    """잎=True. segmented 이미지가 있으면 그걸로(정확), 없으면 채도로 근사"""
    p = seg_idx.get((cls, Path(img_path).stem.lower()))
    if p is not None:
        m = np.asarray(crop_mask(Image.open(p).convert("L"))) > 20
        return m, "segmented"
    hsv = np.asarray(crop(Image.open(img_path).convert("RGB")).convert("HSV")).astype(float) / 255
    return (hsv[..., 1] > 0.18) & (hsv[..., 2] > 0.12), "근사(채도)"


def leaf_stats(cam, mask):
    if cam.sum() < 1e-6:  # CAM이 전부 0 (해당 층에서 근거를 못 찾음) → 판단 불가
        return float("nan"), float(mask.mean()), False
    on_leaf = float((cam * mask).sum() / (cam.sum() + 1e-8))
    y, x = np.unravel_index(np.argmax(cam), cam.shape)
    return on_leaf, float(mask.mean()), bool(mask[y, x])


def overlay(ax, rgb, cam, title, mask=None):
    base = rgb * 0.55 + 0.45 * rgb.mean(axis=2, keepdims=True) * 0.6
    a = (cam ** 1.2)[..., None] * 0.85
    ax.imshow(np.clip(base * (1 - a) + HEAT * a, 0, 1))
    if mask is not None:
        ax.contour(mask.astype(float), levels=[0.5], colors="white", linewidths=0.6)
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="effnet_b0_data_leaf", help="checkpoints/<이름>_best.pt 의 <이름>")
    ap.add_argument("--per-group", type=int, default=2, help="혼동 사례별 오답 수")
    ap.add_argument("--bg-sample", type=int, default=200, help="배경 의존 점검용 사진 수 (0=끔)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ck = ROOT / "checkpoints" / f"{args.model}_best.pt"
    pred_csv = RES / f"eval_{args.model}_test_preds.csv"
    if not ck.exists():
        raise SystemExit(f"가중치 없음: {ck}")
    if not pred_csv.exists():
        raise SystemExit(f"{pred_csv.name} 이 없습니다. 먼저 python evaluate.py 를 실행하세요.")

    rows = list(csv.DictReader(open(pred_csv, encoding="utf-8-sig")))
    test_dir = ROOT / Path(rows[0]["image"]).parts[0] / "test"
    classes = sorted(p.name for p in test_dir.iterdir() if p.is_dir())  # ImageFolder와 같은 순서
    cidx = {c: i for i, c in enumerate(classes)}

    device = get_device()
    state, meta = load_checkpoint(ck)
    model, arch = build_from_state(state, meta.get("arch"), len(classes))
    model.to(device).eval()
    gc = GradCAM(model, target_layer(model, arch))
    seg_idx = build_seg_index(ROOT)
    print(f"모델 {args.model} ({arch}) | device {device} | 잎 마스크: "
          + ("segmented 이미지 사용" if seg_idx else "segmented 폴더 없음 → 채도로 근사(정확도 낮음)"))

    # ── 1) 혼동 사례 고르기 ──
    wrong = [r for r in rows if r["correct"] == "0"]
    cases = []
    for gname, rule in GROUPS:
        hits = sorted([r for r in wrong if rule(r["true"], r["pred"])], key=lambda r: -float(r["confidence"]))
        if not hits:
            print(f"  [{gname}] 이 모델은 해당 오답 없음")
            continue
        for r in hits[: args.per_group]:
            cases.append((gname, r))
        ref = max((r for r in rows if r["correct"] == "1" and r["true"] == hits[0]["true"]),
                  key=lambda r: float(r["confidence"]), default=None)
        if ref:
            cases.append((gname + " (비교: 맞힌 사진)", ref))
    if not cases:  # 위 사례가 하나도 없으면 확신도 높은 오답으로 대체
        cases = [("확신도 높은 오답", r) for r in sorted(wrong, key=lambda r: -float(r["confidence"]))[:6]]

    out_rows, pages, per_page = [], [], 6
    for start in range(0, len(cases), per_page):
        chunk = cases[start:start + per_page]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(9.6, 3.35 * len(chunk)), squeeze=False)
        for r_i, (gname, r) in enumerate(chunk):
            img = Image.open(ROOT / r["image"]).convert("RGB")
            x = eval_tf(img).unsqueeze(0).to(device)
            t, p = cidx[r["true"]], cidx[r["pred"]]
            cams, _ = gc(x, [[p] if p == t else [p, t]])
            rgb = np.asarray(crop(img)).astype(float) / 255
            mask, how = leaf_mask(ROOT / r["image"], r["true"], seg_idx)
            on_p, area, peak_p = leaf_stats(cams[0][0], mask)
            ax = axes[r_i]
            ax[0].imshow(rgb)
            ax[0].contour(mask.astype(float), levels=[0.5], colors="white", linewidths=0.6)
            ax[0].set_title(f"[{gname}]\n정답: {short(r['true'])}", fontsize=8.5, color=INK, loc="left")
            ax[0].axis("off")
            overlay(ax[1], rgb, cams[0][0], f"예측 근거: {short(r['pred'])}\n확신도 {float(r['confidence']):.2f} · 잎 위 {pct(on_p)}", mask)
            if p != t:
                on_t, _, _ = leaf_stats(cams[0][1], mask)
                overlay(ax[2], rgb, cams[0][1], f"정답 클래스 근거: {short(r['true'])}\n잎 위 {pct(on_t)}", mask)
            else:
                on_t = on_p
                ax[2].imshow(mask, cmap="gray")
                ax[2].set_title(f"잎 영역 ({how})\n사진의 {area:.0%}", fontsize=8.5, color=INK)
                ax[2].axis("off")
            out_rows.append(dict(group=gname, image=r["image"], true=r["true"], pred=r["pred"],
                                 confidence=r["confidence"], cam_on_leaf_pred=f"{on_p:.3f}",
                                 cam_on_leaf_true=f"{on_t:.3f}", leaf_area=f"{area:.3f}",
                                 peak_on_leaf=int(peak_p), mask=how))
        fig.text(0.01, 0.003, "주황이 진할수록 해당 클래스 판단에 크게 기여한 영역 · 흰 선 = 잎 경계 · '잎 위 %' = Grad-CAM 강도 중 잎 영역에 있는 비율",
                 fontsize=7.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.012, 1, 1))
        out = RES / f"gradcam_{args.model}_p{len(pages) + 1}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        pages.append(out)

    with open(RES / f"gradcam_{args.model}_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"혼동 사례 {len(cases)}장 → " + ", ".join(str(p.relative_to(ROOT)) for p in pages))

    # ── 2) 배경 의존 점검 ──
    if args.bg_sample > 0:
        rng = random.Random(args.seed)
        right = [r for r in rows if r["correct"] == "1"]
        sample = rng.sample(right, min(args.bg_sample, len(right)))
        stats, bs = [], 16
        for i in range(0, len(sample), bs):
            chunk = sample[i:i + bs]
            x = torch.stack([eval_tf(Image.open(ROOT / r["image"]).convert("RGB")) for r in chunk]).to(device)
            cams, _ = gc(x, [[cidx[r["pred"]]] for r in chunk])
            for r, c in zip(chunk, cams):
                mask, how = leaf_mask(ROOT / r["image"], r["true"], seg_idx)
                on, area, peak = leaf_stats(c[0], mask)
                stats.append(dict(image=r["image"], cls=r["true"], cam_on_leaf=on, leaf_area=area, peak_on_leaf=peak, mask=how))
        ok = [s for s in stats if not np.isnan(s["cam_on_leaf"])]
        on = np.array([s["cam_on_leaf"] for s in ok])
        area = np.array([s["leaf_area"] for s in ok])
        peak = np.array([s["peak_on_leaf"] for s in ok])
        how = {}
        for s in stats:
            how[s["mask"]] = how.get(s["mask"], 0) + 1
        with open(RES / f"gradcam_{args.model}_background.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0]))
            w.writeheader()
            w.writerows(stats)
        print(f"\n■ 배경 의존 점검 (맞힌 test 사진 {len(stats)}장, 잎 마스크 {how}"
              + (f", CAM이 비어 제외 {len(stats) - len(ok)}장" if len(ok) < len(stats) else "") + ")")
        if not ok:
            return
        print(f"  잎이 차지하는 면적 평균          {area.mean():.1%}")
        print(f"  Grad-CAM 강도 중 잎 위 비율 평균  {on.mean():.1%}")
        print(f"  CAM 최고점이 잎 위에 있는 사진    {peak.mean():.1%}")
        print(f"  잎 위 비율이 면적보다 낮은 사진    {(on < area).mean():.1%}  ← 배경 쪽을 더 본 사진")
        print("  해석: 잎 위 비율이 잎 면적보다 충분히 크면, 배경보다 잎을 주로 보고 판단했다는 근거.")
        print("        단, 잎 안의 '촬영 조건' 편향까지 배제하는 것은 아님 (외부 데이터 검증 필요).")


if __name__ == "__main__":
    main()