"""
저장된 모델로 test를 직접 평가해서 숫자를 검증하는 스크립트 (5차시: AI가 낸 숫자 다른 방법으로 재확인)

train.py와 독립적으로 동작:
  - 모델 구조를 이 파일에서 따로 만들고, 저장된 가중치만 불러옴
  - 점수는 scikit-learn으로 계산 (train.py의 직접 구현과 다른 방법)

무엇을 확인하나
  1) test 정확도·macro-F1 이 학습 로그와 같은지
  2) 과적합 점검: 같은 조건(증강 없음)으로 Train 일부 vs Test 점수 간격
  3) 95% 신뢰구간 (부트스트랩) → 점수 차이가 우연 범위인지
  4) 모델 2개 이상이면 McNemar 검정 + F1 차이의 신뢰구간 → "정말 더 나은가"
  5) 가장 많이 헷갈린 클래스 쌍, 틀린 이미지 목록(CSV)

사용법:
  python -m pip install scikit-learn
  python evaluate.py                                   # checkpoints/ 중 data_leaf로 학습한 모델 전부
  python evaluate.py --ckpt checkpoints/resnet50_data_leaf_best.pt checkpoints/resnet50_data_leaf_wd0.05_best.pt
출력: results/eval_<모델이름>_test_preds.csv, results/eval_summary.csv
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

from pre import eval_tf

try:
    from sklearn.metrics import accuracy_score, f1_score
except ImportError:
    raise SystemExit("scikit-learn이 필요합니다:  python -m pip install scikit-learn")

ROOT = Path(__file__).resolve().parent


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)  # 직접 만든 파일이라 신뢰 가능
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    meta = ck if isinstance(ck, dict) else {}
    return state, meta


def build_from_state(state, arch_hint, num_classes):
    """가중치 이름을 보고 구조를 결정 (train.py를 import하지 않음)"""
    keys = set(state.keys())
    arch = arch_hint or ("resnet50" if any(k.startswith("layer4.") for k in keys) else "effnet_b0")
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        if "fc.1.weight" in keys:  # dropout을 넣어 학습한 경우 (Sequential(Dropout, Linear))
            m.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(m.fc.in_features, num_classes))
        else:
            m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "effnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise SystemExit(f"알 수 없는 모델 구조: {arch}")
    m.load_state_dict(state, strict=True)
    return m, arch


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, confs = [], [], []
    for x, y in loader:
        prob = torch.softmax(model(x.to(device)), dim=1).cpu()
        c, p = prob.max(1)
        ys.append(y)
        ps.append(p)
        confs.append(c)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(confs).numpy()


def scores(y, p):
    return accuracy_score(y, p), f1_score(y, p, average="macro", zero_division=0)


def bootstrap_ci(y, p, n_boot, rng, p2=None):
    """test 이미지를 복원추출로 다시 뽑아 점수 분포를 만듦. p2가 있으면 (p - p2)의 F1 차이 분포"""
    n = len(y)
    accs, f1s = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if p2 is None:
            a, f = scores(y[i], p[i])
        else:
            a = accuracy_score(y[i], p[i]) - accuracy_score(y[i], p2[i])
            f = f1_score(y[i], p[i], average="macro", zero_division=0) - f1_score(y[i], p2[i], average="macro", zero_division=0)
        accs.append(a)
        f1s.append(f)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(accs), q(f1s)


def mcnemar_exact(y, pa, pb):
    """A만 맞힌 수(b), B만 맞힌 수(c)로 정확 이항 McNemar 검정 (양측)"""
    ra, rb = pa == y, pb == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", help="평가할 가중치 파일들 (생략 시 자동 선택)")
    ap.add_argument("--data-dir", default="data_leaf")
    ap.add_argument("--train-n", type=int, default=4000, help="과적합 점검용으로 평가할 train 이미지 수 (0=끔)")
    ap.add_argument("--bootstrap", type=int, default=1000, help="부트스트랩 반복 수 (0=끔)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    ckpts = [Path(c) for c in args.ckpt] if args.ckpt else sorted(
        p for p in (ROOT / "checkpoints").glob(f"*{data_dir.name}*_best.pt") if "_smoke" not in p.name)
    if not ckpts:
        raise SystemExit(f"평가할 가중치가 없습니다. checkpoints/ 에 '{data_dir.name}' 이 들어간 *_best.pt 가 있어야 합니다.")
    for c in ckpts:
        if data_dir.name not in c.name:
            print(f"[경고] {c.name}: 이름에 '{data_dir.name}' 이 없습니다. 다른 분할로 학습한 모델이면 "
                  f"그 train 이미지가 이 test에 들어 있을 수 있어 점수가 부풀 수 있습니다.")

    device = get_device()
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)
    classes = test_ds.classes
    kw = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_ds, **kw)
    train_loader = None
    if args.train_n > 0:
        tr = datasets.ImageFolder(data_dir / "train", transform=eval_tf)
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(len(tr), generator=g)[: args.train_n].tolist()
        train_loader = DataLoader(Subset(tr, idx), **kw)
    print(f"device={device} | test {len(test_ds)}장 | 클래스 {len(classes)}개 | train 점검 {args.train_n}장\n")

    rng = np.random.default_rng(args.seed)
    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    preds, rows = {}, []
    for ck in ckpts:
        name = ck.name.replace("_best.pt", "")
        state, meta = load_checkpoint(ck)
        if meta.get("classes") and list(meta["classes"]) != classes:
            raise SystemExit(f"{name}: 학습 때 클래스 목록과 test 폴더 클래스 목록이 다릅니다.")
        model, arch = build_from_state(state, meta.get("arch"), len(classes))
        model.to(device)

        y, p, conf = predict(model, test_loader, device)
        preds[name] = p
        acc, f1 = scores(y, p)
        row = dict(model=name, arch=arch, test_n=len(y), test_acc=acc, test_f1=f1)
        print(f"■ {name} ({arch})")
        print(f"  TEST   acc {acc:.4f} | macro-F1 {f1:.4f}   (틀린 이미지 {int((p != y).sum())}장)")

        if args.bootstrap:
            (al, ah), (fl, fh) = bootstrap_ci(y, p, args.bootstrap, rng)
            row.update(acc_ci_low=al, acc_ci_high=ah, f1_ci_low=fl, f1_ci_high=fh)
            print(f"         95% 신뢰구간: acc [{al:.4f}, {ah:.4f}] | macro-F1 [{fl:.4f}, {fh:.4f}]")

        if train_loader is not None:
            ty, tp, _ = predict(model, train_loader, device)
            tacc, tf1 = scores(ty, tp)
            row.update(train_acc=tacc, train_f1=tf1, gap_f1=tf1 - f1)
            print(f"  TRAIN  acc {tacc:.4f} | macro-F1 {tf1:.4f}   (증강 없이, {len(ty)}장)")
            print(f"  간격 (Train − Test) macro-F1 {tf1 - f1:+.4f}  "
                  + ("→ 작음" if tf1 - f1 < 0.01 else "→ 큼: 과적합 의심") + "  (0.01은 참고용 기준)")

        cm = Counter((classes[a], classes[b]) for a, b in zip(y, p) if a != b)
        if cm:
            print("  가장 많이 헷갈린 쌍 (정답 → 예측):")
            for (a, b), n in cm.most_common(3):
                print(f"    {n:3d}장  {a} → {b}")

        with open(res_dir / f"eval_{name}_test_preds.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["image", "true", "pred", "confidence", "correct"])
            for (path, _), a, b, c in zip(test_ds.samples, y, p, conf):
                w.writerow([Path(path).relative_to(ROOT), classes[a], classes[b], f"{c:.4f}", int(a == b)])
        rows.append(row)
        print()

    # ── 모델끼리 비교 (같은 test 이미지에 대한 짝 비교) ──
    names = list(preds)
    if len(names) > 1:
        print("■ 모델 비교 (McNemar 검정: p < 0.05 이면 차이가 우연이라 보기 어려움)")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                bb, cc, pv = mcnemar_exact(y, preds[a], preds[b])
                line = f"  {a}  vs  {b}\n    {a}만 맞힘 {bb}장 | {b}만 맞힘 {cc}장 | p = {pv:.4g}"
                if args.bootstrap:
                    (dl, dh), (fl, fh) = bootstrap_ci(y, preds[a], args.bootstrap, rng, p2=preds[b])
                    line += f"\n    macro-F1 차이({a} − {b}) 95% 신뢰구간 [{fl:+.4f}, {fh:+.4f}]" \
                            + ("  → 0을 포함: 차이가 확실하지 않음" if fl <= 0 <= fh else "")
                print(line)
        print()

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(res_dir / "eval_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("저장: results/eval_summary.csv, results/eval_<모델>_test_preds.csv")
    print("확인: 위 TEST 숫자가 학습 로그의 'TEST' 줄과 같으면 재현 성공 (MPS 특성상 소수 넷째 자리는 조금 다를 수 있음)")


if __name__ == "__main__":
    main()