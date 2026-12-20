"""
3차시: 기준선 + 모델 순위표 (scoreboard.csv)

기준선 (딥러닝 없이)
  1) 최다 클래스      : 무조건 train에서 가장 많은 클래스로 찍기 ("아무것도 안 함")
  2) 사람 규칙        : 사람이 정한 색 규칙 (아래 human_rule 함수 — 학생이 직접 고쳐 쓰는 자리)
고전 머신러닝 (사진 → 색 히스토그램 512차원 → 분류기)
  3) 로지스틱 회귀
  4) 랜덤 포레스트
딥러닝 (이미 학습한 모델, results/ 의 기록에서 읽음)
  5~) checkpoints/ 의 data_leaf 모델들

순위 = valid macro-F1 (수업 원칙: 모델은 valid로 비교, test는 5차시에 한 번)
  python scoreboard.py              # valid 기준 순위표
  python scoreboard.py --with-test  # test 열까지 (5차시 최종 보고용)
출력: results/scoreboard.csv, results/features_colorhist.npz(특징 캐시)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from joblib import Parallel, delayed
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise SystemExit("scikit-learn이 필요합니다:  python -m pip install scikit-learn")

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SPLITS = ["train", "valid", "test"]


# ─────────────────────────────────────────────
# 사람 규칙 (학생이 정하는 부분)
#   입력: 한 사진의 색 통계 (잎으로 보이는 픽셀 중 비율)
#     green  = 초록 픽셀 비율, brown = 갈색·노란색(병반처럼 보이는) 픽셀 비율, dark = 어두운 반점 비율
#   출력: 클래스 이름 (data_leaf/train 폴더 이름 중 하나)
#   아래는 '예시' 규칙입니다. 수업 원칙대로 본인이 생각한 규칙으로 바꾸고 ai_log.md에 근거를 적으세요.
# ─────────────────────────────────────────────
def human_rule(s, common_healthy, common_disease):
    if s["brown"] < 0.05 and s["dark"] < 0.03:   # 갈색·검은 반점이 거의 없으면 → 건강
        return common_healthy
    return common_disease                          # 반점이 있으면 → 가장 흔한 병


def features(path):
    """색 히스토그램(HSV 8x8x8=512) + 사람 규칙용 색 통계"""
    img = Image.open(path).convert("RGB").resize((128, 128))
    hsv = np.asarray(img.convert("HSV")).astype(np.int32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    idx = (h // 32) * 64 + (s // 32) * 8 + (v // 32)
    hist = np.bincount(idx.ravel(), minlength=512).astype(np.float32)
    hist /= hist.sum()
    leaf = (s > 40) & (v > 30)                     # 채도 있는 픽셀 = 잎으로 근사 (회색 배경 제외)
    n = max(int(leaf.sum()), 1)
    hd = h * 360 / 255
    green = ((hd >= 70) & (hd < 170) & leaf).sum() / n
    brown = (((hd < 60) | (hd >= 330)) & leaf & (v > 60)).sum() / n
    dark = (leaf & (v <= 60)).sum() / n
    return hist, (green, brown, dark)


def load_features(data_dir, workers):
    cache = RES / "features_colorhist.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if z["data_dir"].item() == str(data_dir):
            print(f"특징 캐시 사용: {cache.relative_to(ROOT)}")
            return {k: z[k] for k in z.files}, list(z["classes"])
    classes = sorted(p.name for p in (data_dir / "train").iterdir() if p.is_dir())
    out = {"data_dir": np.array(str(data_dir)), "classes": np.array(classes)}
    for sp in SPLITS:
        items = [(p, i) for i, c in enumerate(classes) for p in sorted((data_dir / sp / c).iterdir())
                 if not p.name.startswith(".")]
        t0 = time.time()
        res = Parallel(n_jobs=workers, batch_size=64)(delayed(features)(p) for p, _ in items)
        out[f"X_{sp}"] = np.stack([r[0] for r in res])
        out[f"S_{sp}"] = np.array([r[1] for r in res], dtype=np.float32)
        out[f"y_{sp}"] = np.array([i for _, i in items])
        print(f"  {sp}: {len(items)}장 특징 추출 {time.time() - t0:.0f}초")
    np.savez_compressed(cache, **out)
    return out, classes


def score(y, p):
    return accuracy_score(y, p), f1_score(y, p, average="macro", zero_division=0)


def count_params(arch):
    try:
        from torchvision import models
        m = models.resnet50(num_classes=38) if arch == "resnet50" else models.efficientnet_b0(num_classes=38)
        return sum(p.numel() for p in m.parameters())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_leaf")
    ap.add_argument("--with-test", action="store_true", help="test 열 포함 (5차시 최종 보고용)")
    ap.add_argument("--workers", type=int, default=-1)
    args = ap.parse_args()
    data_dir = ROOT / args.data_dir
    RES.mkdir(exist_ok=True)

    print("■ 색 특징 추출 (처음 한 번만, 몇 분 걸림)")
    F, classes = load_features(data_dir, args.workers)
    y = {sp: F[f"y_{sp}"] for sp in SPLITS}
    rows = []

    def add(name, kind, n_params, pv, pt, note=""):
        va, vf = score(y["valid"], pv)
        ta, tf = score(y["test"], pt)
        rows.append(dict(model=name, type=kind, params=n_params, valid_acc=va, valid_f1=vf,
                         test_acc=ta, test_f1=tf, note=note))
        print(f"  {name:32s} valid acc {va:.4f} | macro-F1 {vf:.4f}")

    print("\n■ 기준선 · 고전 머신러닝")
    dummy = DummyClassifier(strategy="most_frequent").fit(F["X_train"], y["train"])
    add("최다 클래스 찍기", "기준선", 0, dummy.predict(F["X_valid"]), dummy.predict(F["X_test"]),
        f"항상 '{classes[dummy.predict(F['X_valid'][:1])[0]]}'")

    counts = np.bincount(y["train"], minlength=len(classes))
    healthy = [i for i, c in enumerate(classes) if c.endswith("healthy")]
    disease = [i for i, c in enumerate(classes) if not c.endswith("healthy")]
    ch, cd = max(healthy, key=counts.__getitem__), max(disease, key=counts.__getitem__)

    def rule_pred(S):
        name_of = {i: c for i, c in enumerate(classes)}
        idx = {c: i for i, c in enumerate(classes)}
        return np.array([idx[human_rule(dict(green=g, brown=b, dark=d), name_of[ch], name_of[cd])] for g, b, d in S])
    add("사람 규칙 (색)", "기준선", 0, rule_pred(F["S_valid"]), rule_pred(F["S_test"]), "human_rule 함수 참고")

    t0 = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    lr.fit(F["X_train"], y["train"])
    add("색 히스토그램 + 로지스틱 회귀", "고전 ML", lr[-1].coef_.size + lr[-1].intercept_.size,
        lr.predict(F["X_valid"]), lr.predict(F["X_test"]), f"학습 {time.time() - t0:.0f}초")

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=200, n_jobs=args.workers, random_state=42).fit(F["X_train"], y["train"])
    add("색 히스토그램 + 랜덤 포레스트", "고전 ML", sum(t.tree_.node_count for t in rf.estimators_),
        rf.predict(F["X_valid"]), rf.predict(F["X_test"]), f"학습 {time.time() - t0:.0f}초, 파라미터=전체 노드 수")

    print("\n■ 딥러닝 (results/ 의 학습 기록 + evaluate.py 결과)")
    ev = {}
    ev_path = RES / "eval_summary.csv"
    if ev_path.exists():
        ev = {r["model"]: r for r in csv.DictReader(open(ev_path, encoding="utf-8-sig"))}
    for sp in sorted(RES.glob(f"*{Path(args.data_dir).name}*_summary.json")):
        name = sp.name[: -len("_summary.json")]
        if "_smoke" in name or name.startswith("eval") or name.startswith("bg_test"):
            continue
        s = json.load(open(sp, encoding="utf-8"))
        h = s.get("history") or []
        if not h:
            continue
        best = max(h, key=lambda e: e["val_f1"])
        arch = "resnet50" if name.startswith("resnet50") else "effnet_b0"
        e = ev.get(name, {})
        test_acc = float(e["test_acc"]) if e.get("test_acc") else s.get("test_acc")
        test_f1 = float(e["test_f1"]) if e.get("test_f1") else s.get("test_f1")
        stage = "H" if best["stage"] == "head" else "F"
        rows.append(dict(model=name, type="딥러닝", params=count_params(arch),
                         valid_acc=best["val_acc"], valid_f1=best["val_f1"],
                         test_acc=test_acc, test_f1=test_f1, note=f"best epoch {stage}{best['epoch']}"))
        print(f"  {name:32s} valid acc {best['val_acc']:.4f} | macro-F1 {best['val_f1']:.4f}")

    rows.sort(key=lambda r: -r["valid_f1"])
    cols = ["rank", "model", "type", "params", "valid_acc", "valid_f1"] + \
           (["test_acc", "test_f1"] if args.with_test else []) + ["note"]
    with open(RES / "scoreboard.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows, 1):
            r["rank"] = i
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})

    print("\n========== 순위표 (valid macro-F1 순) ==========")
    print(f"{'순위':>3} {'모델':34s} {'종류':6s} {'파라미터':>12} {'valid acc':>9} {'valid F1':>9}"
          + (f" {'test acc':>9} {'test F1':>8}" if args.with_test else ""))
    for r in rows:
        p = f"{r['params']:,}" if r["params"] else "-"
        line = f"{r['rank']:>3} {r['model']:34s} {r['type']:6s} {p:>12} {r['valid_acc']:9.4f} {r['valid_f1']:9.4f}"
        if args.with_test:
            line += f" {r['test_acc'] or 0:9.4f} {r['test_f1'] or 0:8.4f}"
        print(line)
    print(f"\n저장: results/scoreboard.csv  (기준: 무작위 {1 / len(classes):.1%})")
    print("※ valid는 공식 train에서 이미지 단위로 뽑아 다소 낙관적 — 모든 모델에 같은 조건이라 순위 비교에는 문제없음")


if __name__ == "__main__":
    main()