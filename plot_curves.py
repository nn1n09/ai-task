
"""
과적합 점검 그래프 (4차시 산출물)

results/*_summary.json (train.py가 저장한 epoch별 기록)을 읽어
모델·분할별로 Train vs Valid 곡선을 그림.

왼쪽: 정확도, 전체 epoch (헤드 학습 → 파인튜닝)
오른쪽: Macro-F1, 파인튜닝 구간 확대
추가: Epoch별 Train-Valid 성능 차이 및 Valid F1 변화량 분석

사용법:
  python plot_curves.py
  python plot_curves.py effnet_b0_data_leaf
  python plot_curves.py effnet_b0_data_leaf resnet18_data_leaf

출력:
  results/overfit_curves.png
  results/overfit_gap.csv
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ─────────────────────────────────────────────
# 1. 기본 설정
# ─────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

RES.mkdir(parents=True, exist_ok=True)

# 한글 글꼴 (macOS → Windows → Linux)
for name in [
    "AppleGothic",
    "Apple SD Gothic Neo",
    "Malgun Gothic",
    "NanumGothic",
    "Noto Sans CJK KR",
    "Noto Sans CJK JP"
]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break

plt.rcParams["axes.unicode_minus"] = False

TRAIN_C = "#257de0"
VALID_C = "#f47230"

INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"


# ─────────────────────────────────────────────
# 2. 결과 파일 불러오기
# ─────────────────────────────────────────────

if len(sys.argv) > 1:
    names = sys.argv[1:]
else:
    names = sorted(
        p.name[:-len("_summary.json")]
        for p in RES.glob("*_summary.json")
        if "_smoke" not in p.name
    )

runs = []

for name in names:
    path = RES / f"{name}_summary.json"

    if not path.exists():
        print(f"[건너뜀] 결과 파일 없음: {path}")
        continue

    try:
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)

        history = summary.get("history")

        if not isinstance(history, list) or not history:
            print(f"[건너뜀] 학습 기록이 비어 있음: {name}")
            continue

        runs.append((name, summary))

    except (json.JSONDecodeError, OSError) as e:
        print(f"[오류] {name}: {e}")
        continue

if not runs:
    sys.exit("그릴 결과가 없습니다. 먼저 train.py를 실행하세요.")


# ─────────────────────────────────────────────
# 3. 그래프 스타일
# ─────────────────────────────────────────────

def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)

    ax.tick_params(
        colors=MUTED,
        labelsize=9,
        length=0
    )

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.8
    )

    ax.set_axisbelow(True)


def end_label(ax, x, y, label, color, dy):
    ax.annotate(
        label,
        (x, y),
        xytext=(6, dy),
        textcoords="offset points",
        color=INK,
        fontsize=9,
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.15",
            fc="white",
            ec=color,
            lw=1
        )
    )


# ─────────────────────────────────────────────
# 4. 학습 기록 검증 및 분석
# ─────────────────────────────────────────────

valid_runs = []

gap_rows = []

for name, summary in runs:
    history = summary["history"]

    required = [
        "stage",
        "epoch",
        "val_acc",
        "val_f1",
        "train_acc",
        "train_f1"
    ]

    missing = [
        key
        for key in required
        if any(key not in e for e in history)
    ]

    if missing:
        print(f"[건너뜀] {name}: 필수 항목 누락 {missing}")
        continue

    # Train 평가 조건 확인
    # 모든 Epoch에 train_eval_f1이 존재하면
    # 증강 없이 평가한 Train 점수를 사용한다.
    plain = all(
        e.get("train_eval_f1") is not None
        and e.get("train_eval_acc") is not None
        for e in history
    )

    TA = "train_eval_acc" if plain else "train_acc"
    TF = "train_eval_f1" if plain else "train_f1"

    train_name = "Train(증강X)" if plain else "Train"

    # Head / Fine-tuning 구간 확인
    head_indices = [
        i for i, e in enumerate(history)
        if e["stage"] == "head"
    ]

    fine_indices = [
        i for i, e in enumerate(history)
        if e["stage"] != "head"
    ]

    if not fine_indices:
        print(f"[주의] {name}: 파인튜닝 기록이 없습니다.")

    # 점수 데이터 검증
    score_keys = [TA, TF, "val_acc", "val_f1"]

    invalid = False

    for i, e in enumerate(history):
        for key in score_keys:
            value = e.get(key)

            if (
                not isinstance(value, (int, float))
                or not (0 <= value <= 1)
            ):
                print(
                    f"[건너뜀] {name}: "
                    f"{i + 1}번째 Epoch의 {key} 값이 올바르지 않습니다."
                )
                invalid = True
                break

        if invalid:
            break

    if invalid:
        continue

    # Epoch별 지표 계산
    for i, e in enumerate(history):
        train_acc = e[TA]
        valid_acc = e["val_acc"]

        train_f1 = e[TF]
        valid_f1 = e["val_f1"]

        # Train - Valid 성능 차이
        gap_acc = train_acc - valid_acc
        gap_f1 = train_f1 - valid_f1

        # 이전 Epoch 대비 Valid F1 변화량
        if i == 0:
            f1_change = None
        else:
            f1_change = (
                valid_f1 - history[i - 1]["val_f1"]
            )

        label = (
            f"H{e['epoch']}"
            if e["stage"] == "head"
            else f"F{e['epoch']}"
        )

        gap_rows.append([
            name,
            label,
            train_acc,
            valid_acc,
            gap_acc,
            train_f1,
            valid_f1,
            gap_f1,
            f1_change
        ])

    valid_runs.append({
        "name": name,
        "summary": summary,
        "history": history,
        "TA": TA,
        "TF": TF,
        "train_name": train_name,
        "head_count": len(head_indices),
        "fine_indices": fine_indices
    })

if not valid_runs:
    sys.exit("유효한 학습 기록이 없습니다.")


# ─────────────────────────────────────────────
# 5. 그래프 생성
# ─────────────────────────────────────────────

fig, axes = plt.subplots(
    len(valid_runs),
    2,
    figsize=(11, 3.8 * len(valid_runs)),
    squeeze=False
)

for r, run in enumerate(valid_runs):

    name = run["name"]
    summary = run["summary"]
    history = run["history"]

    TA = run["TA"]
    TF = run["TF"]

    train_name = run["train_name"]
    n_head = run["head_count"]

    x = list(range(1, len(history) + 1))

    labels = [
        f"H{e['epoch']}" if e["stage"] == "head"
        else f"F{e['epoch']}"
        for e in history
    ]

    train_acc = [e[TA] for e in history]
    valid_acc = [e["val_acc"] for e in history]

    train_f1 = [e[TF] for e in history]
    valid_f1 = [e["val_f1"] for e in history]

    # ── 왼쪽: 정확도 전체 ──

    ax = axes[r][0]
    style(ax)

    ax.plot(
        x,
        train_acc,
        color=TRAIN_C,
        lw=2,
        marker="o",
        ms=4,
        label=train_name
    )

    ax.plot(
        x,
        valid_acc,
        color=VALID_C,
        lw=2,
        marker="s",
        ms=4,
        label="Valid"
    )

    if 0 < n_head < len(history):
        ax.axvline(
            n_head + 0.5,
            color=MUTED,
            lw=1,
            ls=(0, (3, 3))
        )

        ax.text(
            n_head / 2 + 0.5,
            1.003,
            "헤드만 학습",
            ha="center",
            fontsize=8.5,
            color=MUTED
        )

        ax.text(
            n_head + (len(history) - n_head) / 2 + 0.5,
            1.003,
            "전체 파인튜닝",
            ha="center",
            fontsize=8.5,
            color=MUTED
        )

    elif n_head == len(history):
        ax.text(
            0.5,
            1.003,
            "헤드만 학습",
            transform=ax.transAxes,
            ha="center",
            fontsize=8.5,
            color=MUTED
        )

    ax.set_ylim(0, 1.05)

    ax.set_xticks(x, labels, fontsize=8)

    ax.set_ylabel(
        "정확도",
        color=MUTED,
        fontsize=9
    )

    ax.set_title(
        f"{name} — 정확도 (전체 Epoch)",
        loc="left",
        fontsize=11,
        color=INK
    )

    ax.legend(
        frameon=False,
        fontsize=9,
        loc="lower right"
    )

    # ── 오른쪽: Macro-F1 ──

    ax = axes[r][1]
    style(ax)

    fine_indices = run["fine_indices"]

    if fine_indices:

        fx = [x[i] for i in fine_indices]
        tf = [train_f1[i] for i in fine_indices]
        vf = [valid_f1[i] for i in fine_indices]

        ax.plot(
            fx,
            tf,
            color=TRAIN_C,
            lw=2,
            marker="o",
            ms=4,
            label=train_name
        )

        ax.plot(
            fx,
            vf,
            color=VALID_C,
            lw=2,
            marker="s",
            ms=4,
            label="Valid"
        )

        # 최고 Valid Macro-F1 표시
        best = max(
            range(len(vf)),
            key=vf.__getitem__
        )

        ax.scatter(
            [fx[best]],
            [vf[best]],
            s=90,
            facecolor="none",
            edgecolor=INK,
            lw=1.2,
            zorder=5
        )

        ax.annotate(
            "저장 기준\n(valid 최고)",
            (fx[best], vf[best]),
            xytext=(-40, -45),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=MUTED,
            arrowprops=dict(
                arrowstyle="-",
                color=MUTED,
                lw=0.8
            )
        )

        lo = min(tf + vf)
        hi = max(tf + vf)

        # 성능 차이가 잘 보이도록 확대
        margin = max(0.005, (hi - lo) * 0.2)

        ax.set_ylim(
            max(0, lo - margin),
            min(1.01, hi + margin)
        )

        ax.set_xlim(
            fx[0] - 0.5,
            fx[-1] + 1.5
        )

        ax.set_xticks(
            fx,
            [labels[i] for i in fine_indices],
            fontsize=8
        )

        # 마지막 Fine-tuning Epoch 점수 표시
        up = 7 if tf[-1] >= vf[-1] else -7

        end_label(
            ax,
            fx[-1],
            tf[-1],
            f"{train_name} {tf[-1]:.4f}",
            TRAIN_C,
            up
        )

        end_label(
            ax,
            fx[-1],
            vf[-1],
            f"Valid {vf[-1]:.4f}",
            VALID_C,
            -up
        )

        # Test 결과 표시
        test_f1 = summary.get("test_f1")

        test_txt = (
            f"Test Macro-F1 {test_f1:.4f} (최종 평가)"
            if test_f1 is not None
            else "Test 미평가 (--skip-test)"
        )

        ax.text(
            0.01,
            0.04,
            test_txt,
            transform=ax.transAxes,
            fontsize=8.5,
            color=MUTED
        )

    else:
        ax.text(
            0.5,
            0.5,
            "파인튜닝 데이터 없음",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=MUTED
        )

    ax.set_ylabel(
        "Macro-F1",
        color=MUTED,
        fontsize=9
    )

    ax.set_title(
        "Macro-F1 (파인튜닝 구간 확대)",
        loc="left",
        fontsize=11,
        color=INK
    )

    ax.legend(
        frameon=False,
        fontsize=9,
        loc="lower right"
    )


# ─────────────────────────────────────────────
# 6. 그래프 설명 및 저장
# ─────────────────────────────────────────────

fig.text(
    0.01,
    0.005,
    "※ Train = 증강 및 Dropout이 적용된 학습 점수. "
    "Train(증강X) = 증강 없이 평가한 Train 점수. "
    "과적합 신호 = Train 성능은 상승하지만 Valid 성능이 정체·하락하고 "
    "두 점수의 간격이 지속적으로 벌어지는 현상.",
    fontsize=8,
    color=MUTED
)

fig.tight_layout(
    rect=(0, 0.03, 1, 1)
)

out = RES / "overfit_curves.png"

fig.savefig(
    out,
    dpi=160,
    bbox_inches="tight"
)

plt.close(fig)


# ─────────────────────────────────────────────
# 7. CSV 저장
# ─────────────────────────────────────────────

csv_path = RES / "overfit_gap.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "run",
        "epoch",
        "train_acc",
        "val_acc",
        "gap_acc(train-valid)",
        "train_f1",
        "val_f1",
        "gap_f1(train-valid)",
        "val_f1_change"
    ])

    writer.writerows(gap_rows)


# ─────────────────────────────────────────────
# 8. 최종 결과 출력
# ─────────────────────────────────────────────

print("\n========== 과적합 점검 결과 ==========\n")

for run in valid_runs:

    name = run["name"]
    summary = run["summary"]
    history = run["history"]

    TA = run["TA"]
    TF = run["TF"]

    last = history[-1]

    # 최고 Valid F1 Epoch
    best_idx = max(
        range(len(history)),
        key=lambda i: history[i]["val_f1"]
    )

    best = history[best_idx]

    # 마지막 Epoch 성능
    last_gap = last[TF] - last["val_f1"]

    # 최고 Valid F1 모델의 Test 성능
    test_f1 = summary.get("test_f1")

    print(f"[{name}]")

    print(
        f"최고 Valid F1: "
        f"{best['val_f1']:.4f} "
        f"(Epoch {best['epoch']})"
    )

    print(
        f"마지막 Epoch: "
        f"Train F1 {last[TF]:.4f} | "
        f"Valid F1 {last['val_f1']:.4f} | "
        f"Gap {last_gap:+.4f}"
    )

    print(
        "Test F1: "
        + (f"{test_f1:.4f}" if test_f1 is not None else "미평가")
    )

    print()

print("======================================")
print(f"그래프 저장: {out.relative_to(ROOT)}")
print(f"CSV 저장: {csv_path.relative_to(ROOT)}")
