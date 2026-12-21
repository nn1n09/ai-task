# table_metrics.py
# 보고서 3절 표(양식: 정밀도 · 재현율 · F1 · AUC · 1순위 지표)를 채우는 숫자를 계산합니다.
#   - 정밀도·재현율·F1·AUC : '병든 잎 찾기'(병 = 양성, 건강 = 음성) 기준
#       예측 클래스가 병 클래스면 '병'으로 판정. AUC는 '병일 확률'(=1 − 건강 클래스 확률의 합)로 계산
#   - 1순위 지표 : 38개 클래스 macro-F1 (지금까지 쓴 값과 같음)
# 모델 6개: 아무것도 안 함, 사람 규칙, 색 히스토그램 + 로지스틱 회귀, 색 히스토그램 + 랜덤 포레스트, EfficientNet-B0, EfficientNet-B0 + 배경 교체 증강
# 실행: python table_metrics.py            (valid만)
#       python table_metrics.py --with-test (test 열도 함께)
# 확률 보정(prior-correct)은 하지 않은 원래 예측 기준입니다 (순위표 scoreboard.py와 같은 기준).

import argparse
import csv

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import datasets

from evaluate import build_from_state, get_device, load_checkpoint
from pre import eval_tf
from scoreboard import RES, ROOT, human_rule, load_features
from threshold import probs

DEEP = [("EfficientNet-B0", "effnet_b0_data_leaf"),
        ("EfficientNet-B0 + 배경 교체 증강", "effnet_b0_data_leaf_bgaug0.5")]


def metrics(y, pred, p_disease, healthy):
    """y, pred: 클래스 번호 / p_disease: 병일 확률(또는 점수)"""
    is_d = ~np.isin(y, healthy)                 # 정답이 병인가
    pr_d = ~np.isin(pred, healthy)              # 예측이 병인가
    return dict(precision=precision_score(is_d, pr_d, zero_division=0),
                recall=recall_score(is_d, pr_d, zero_division=0),
                f1=f1_score(is_d, pr_d, zero_division=0),
                auc=roc_auc_score(is_d, p_disease),
                macro_f1=f1_score(y, pred, average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_leaf")
    ap.add_argument("--with-test", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    data_dir = ROOT / args.data_dir
    splits = ["valid"] + (["test"] if args.with_test else [])

    # 1) 색 특징 (scoreboard.py가 만든 캐시를 그대로 씀)
    F, classes = load_features(data_dir, -1)
    classes = [str(c) for c in classes]
    healthy = [i for i, c in enumerate(classes) if c.endswith("healthy")]
    y = {sp: F[f"y_{sp}"] for sp in ["train"] + splits}
    rows = []

    def add(name, sp, pred, p_dis):
        m = metrics(y_now[sp], pred, p_dis, healthy)
        rows.append(dict(model=name, split=sp, **m))

    y_now = y
    # 2) 아무것도 안 함: 항상 가장 많은 클래스 → 병일 확률은 모든 사진에서 같음
    dummy = DummyClassifier(strategy="most_frequent").fit(F["X_train"], y["train"])
    for sp in splits:
        pred = dummy.predict(F[f"X_{sp}"])
        add("아무것도 안 함", sp, pred, np.ones(len(pred)))

    # 3) 사람 규칙: 판정은 규칙 그대로, AUC 점수는 '갈색 + 어두운 반점 비율'(규칙이 보는 값)
    counts = np.bincount(y["train"], minlength=len(classes))
    disease = [i for i in range(len(classes)) if i not in healthy]
    ch = max(healthy, key=counts.__getitem__)
    cd = max(disease, key=counts.__getitem__)
    idx = {c: i for i, c in enumerate(classes)}
    for sp in splits:
        S = F[f"S_{sp}"]
        pred = np.array([idx[human_rule(dict(green=g, brown=b, dark=d), classes[ch], classes[cd])] for g, b, d in S])
        add("사람 규칙 (색)", sp, pred, S[:, 1] + S[:, 2])

    # 4-1) 색 히스토그램 + 로지스틱 회귀 (scoreboard.py와 같은 설정: 표준화 → 로지스틱, Pipeline)
    print("로지스틱 회귀 학습 중 (1~2분)...")
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(F["X_train"], y["train"])
    for sp in splits:
        P = lr.predict_proba(F[f"X_{sp}"])
        add("색 히스토그램 + 로지스틱 회귀", sp, P.argmax(1), 1 - P[:, healthy].sum(1))

    # 4-2) 색 히스토그램 + 랜덤 포레스트 (scoreboard.py와 같은 설정, random_state=42)
    print("랜덤 포레스트 학습 중 (1~2분)...")
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42).fit(F["X_train"], y["train"])
    for sp in splits:
        P = rf.predict_proba(F[f"X_{sp}"])
        add("색 히스토그램 + 랜덤 포레스트", sp, P.argmax(1), 1 - P[:, healthy].sum(1))

    # 5) 딥러닝 2개: 저장된 가중치로 확률 계산 (학습 없음)
    device = get_device()
    dsets = {sp: datasets.ImageFolder(data_dir / sp, transform=eval_tf) for sp in splits}
    assert dsets["valid"].classes == classes, "클래스 순서가 다릅니다"
    y_now = {sp: np.array(dsets[sp].targets) for sp in splits}
    for title, name in DEEP:
        print(f"{title} 예측 중...")
        state, meta = load_checkpoint(ROOT / "checkpoints" / f"{name}_best.pt")
        model, _ = build_from_state(state, meta.get("arch"), len(classes))
        model.to(device)
        for sp in splits:
            P = probs(model, dsets[sp], device, 64, args.workers)
            add(title, sp, P.argmax(1), 1 - P[:, healthy].sum(1))

    # 6) 출력 + 저장 (valid 1순위 지표 순으로 순위)
    order = sorted({r["model"] for r in rows},
                   key=lambda m: -next(r["macro_f1"] for r in rows if r["model"] == m and r["split"] == "valid"))
    with open(RES / "table_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "model", "split", "precision", "recall", "f1", "auc", "macro_f1"])
        w.writeheader()
        for sp in splits:
            print(f"\n===== {sp} (병 = 양성) =====")
            print(f"{'순위':>3} {'모델':30s} {'정밀도':>7} {'재현율':>7} {'F1':>7} {'AUC':>7} {'macro-F1':>9}")
            for k, m in enumerate(order, 1):
                r = next(r for r in rows if r["model"] == m and r["split"] == sp)
                print(f"{k:>3} {m:30s} {r['precision']:7.4f} {r['recall']:7.4f} {r['f1']:7.4f} "
                      f"{r['auc']:7.4f} {r['macro_f1']:9.4f}")
                w.writerow({"rank": k, **{q: (f"{v:.4f}" if isinstance(v, float) else v) for q, v in r.items()}})
    print("\n저장: results/table_metrics.csv")


if __name__ == "__main__":
    main()