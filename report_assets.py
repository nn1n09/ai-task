# report_assets.py
# 보고서 그림 1·2와 4절(예산 K) 숫자를 만드는 파일
#   그림 1: results/eda_class_counts.png  (클래스별 train 사진 수)
#   그림 2: results/eda_crop_health.png   (작물별 건강/병 사진 수)
#   숫자  : results/threshold_choice_prior.csv 에서 최종 모델의 test 행을 출력
# 실행: python report_assets.py   (data_leaf/train 폴더 사진 수만 셉니다. 학습 없음)

import csv
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")          # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import platform

# 한글이 네모로 깨지지 않게 Mac 기본 한글 글꼴 사용
if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

TRAIN_DIR = "data_leaf/train"
OUT_DIR = "results"
FINAL = "bgaug"                # 최종 모델 이름에 들어 있는 글자
IMG_EXT = (".jpg", ".jpeg", ".png")
os.makedirs(OUT_DIR, exist_ok=True)

# 1) 클래스(폴더)마다 사진 수 세기
counts = {}
for cls in sorted(os.listdir(TRAIN_DIR)):
    path = os.path.join(TRAIN_DIR, cls)
    if os.path.isdir(path):
        counts[cls] = sum(f.lower().endswith(IMG_EXT) for f in os.listdir(path))

total = sum(counts.values())
big = max(counts, key=counts.get)
small = min(counts, key=counts.get)
print(f"train 사진 {total:,}장, 클래스 {len(counts)}개")
print(f"가장 많은 클래스: {big} {counts[big]:,}장 / 가장 적은 클래스: {small} {counts[small]:,}장"
      f" → {counts[big] / counts[small]:.1f}배")

# 2) 그림 1: 클래스별 사진 수 (많은 순서, 가로 막대)
items = sorted(counts.items(), key=lambda kv: kv[1])          # 아래에서 위로 커지게
names = [k.replace("___", " / ").replace("_", " ") for k, _ in items]
vals = [v for _, v in items]
colors = ["#2a9d8f" if "healthy" in k else "#e76f51" for k, _ in items]

fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(names, vals, color=colors, height=0.75)
for y, v in enumerate(vals):
    ax.text(v + 20, y, f"{v:,}", va="center", fontsize=7, color="#333")
ax.set_xlabel("train 사진 수")
ax.set_title(f"클래스별 train 사진 수 (총 {total:,}장, 초록=건강 / 주황=병)")
ax.tick_params(axis="y", labelsize=7)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#ddd", linewidth=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/eda_class_counts.png", dpi=150)
plt.close(fig)

# 3) 그림 2: 작물별 건강/병 사진 수
healthy, disease = Counter(), Counter()
for cls, n in counts.items():
    crop = cls.split("___")[0].replace("_", " ")
    if "healthy" in cls:
        healthy[crop] += n
    else:
        disease[crop] += n
crops = sorted(set(healthy) | set(disease), key=lambda c: healthy[c] + disease[c])
h = [healthy[c] for c in crops]
d = [disease[c] for c in crops]

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(crops, h, color="#2a9d8f", label="건강", height=0.7)
ax.barh(crops, d, left=h, color="#e76f51", label="병", height=0.7,
        edgecolor="white", linewidth=1)              # 두 막대 사이 흰 틈
for y, (a, b) in enumerate(zip(h, d)):
    ax.text(a + b + 30, y, f"건강 {a:,} / 병 {b:,}", va="center", fontsize=7, color="#333")
ax.set_xlabel("train 사진 수")
ax.set_title("작물별 건강·병 사진 수")
ax.legend(loc="lower right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#ddd", linewidth=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/eda_crop_health.png", dpi=150)
plt.close(fig)

only_h = [c for c in crops if disease[c] == 0]
only_d = [c for c in crops if healthy[c] == 0]
print("건강 사진만 있는 작물:", ", ".join(only_h) or "없음")
print("병 사진만 있는 작물:", ", ".join(only_d) or "없음")

# 4) 4절 숫자: 최종 모델의 test 행 그대로 출력
csv_path = f"{OUT_DIR}/threshold_choice_prior.csv"
if not os.path.exists(csv_path):
    print(f"\n{csv_path} 가 없습니다. 먼저 python threshold.py --prior-correct --with-test 실행")
else:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if FINAL in " ".join(r.values()) and "test" in " ".join(r.values())]
    print(f"\n[{csv_path}] 최종 모델 test 행 {len(rows)}개")
    for r in rows:
        for k, v in r.items():
            print(f"  {k}: {v}")
        flagged = r.get("catch_flagged")
        caught = r.get("catch_errors_caught")
        left = r.get("catch_errors_left")
        if flagged and caught and left:
            # catch_errors_caught 는 '걸러낸 비율'(0~1), catch_errors_left 는 '남은 오답 수'
            flagged, ratio, left = float(flagged), float(caught), float(left)
            errors = round(left / (1 - ratio))         # test 전체 오답 수
            caught = errors - left                     # 걸러낸 오답 수
            random_hit = flagged * errors / 10709      # 무작위로 같은 수를 골랐을 때 기대 오답
            print(f"  → K={flagged:.0f}장 중 오답 {caught:.0f}장 (전체 오답 {errors:.0f}장의 "
                  f"{caught / errors:.0%}), 무작위면 {random_hit:.1f}장 → {caught / random_hit:.0f}배")

print("\n저장:", f"{OUT_DIR}/eda_class_counts.png,", f"{OUT_DIR}/eda_crop_health.png")