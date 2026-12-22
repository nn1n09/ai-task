# report_figs.py
# 양식의 필수 그림 중 아직 없는 2개를 만듭니다.
#   results/scoreboard_bar.png : 순위표 막대그래프 (scoreboard.csv의 valid macro-F1)
#   results/confusion_final.png: 최종 모델 혼동행렬 (병/건강, 임계값 0.30, test)
# 실행: python report_figs.py   (학습·예측 없음, 이미 저장된 csv만 읽음)

import csv
import os
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"   # 한글 깨짐 방지
plt.rcParams["axes.unicode_minus"] = False

RES = "results"
FINAL = "effnet_b0_data_leaf_bgaug0.5"
NAMES = {  # 그래프에 보일 이름
    "effnet_b0_data_leaf": "EfficientNet-B0",
    "effnet_b0_data_leaf_bgaug0.5": "EfficientNet-B0 + 배경 바꾸기 (최종)",
    "resnet50_data_leaf": "ResNet50 (wd 0.0001)",
    "resnet50_data_leaf_wd0.05": "ResNet50 (wd 0.05)",
}

# 1) 순위표 막대그래프
KEEP = ["최다 클래스 찍기", "사람 규칙 (색)", "색 히스토그램 + 랜덤 포레스트",
        "effnet_b0_data_leaf", "effnet_b0_data_leaf_bgaug0.5"]   # 보고서에 넣을 5개만
rows = [r for r in csv.DictReader(open(f"{RES}/scoreboard.csv", encoding="utf-8-sig")) if r["model"] in KEEP]
rows.sort(key=lambda r: float(r["valid_f1"]))          # 아래에서 위로 높아지게
names = [NAMES.get(r["model"], r["model"]) for r in rows]
vals = [float(r["valid_f1"]) for r in rows]
colors = ["#e76f51" if r["model"] == FINAL else "#8d99ae" for r in rows]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(names, vals, color=colors, height=0.6)
for y, v in enumerate(vals):
    ax.text(v + 0.01, y, f"{v:.4f}", va="center", fontsize=9)
ax.set_xlim(0, 1.12)
ax.set_xlabel("valid macro-F1 (1순위 지표)")
ax.set_title("모델 순위표 (주황 = 최종 모델)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#ddd", linewidth=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{RES}/scoreboard_bar.png", dpi=150)
plt.close(fig)

# 2) 혼동행렬 (병 = 양성). 놓침·헛경보는 threshold.py 결과, 전체 장수는 test 폴더에서 셈
row = next(r for r in csv.DictReader(open(f"{RES}/threshold_choice_prior.csv", encoding="utf-8-sig"))
           if r["model"] == FINAL and r["split"] == "test")
miss, fa = int(float(row["missed"])), int(float(row["false_alarm"]))
n_d = n_h = 0
for c in os.listdir("data_leaf/test"):
    p = os.path.join("data_leaf/test", c)
    if os.path.isdir(p):
        n = sum(not f.startswith(".") for f in os.listdir(p))
        if c.endswith("healthy"):
            n_h += n
        else:
            n_d += n
cm = [[n_d - miss, miss], [fa, n_h - fa]]

fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow([[1, 0], [0, 1]], cmap="Greens", vmin=-0.5, vmax=1.6)   # 맞힌 칸만 초록
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center", fontsize=16)
ax.set_xticks([0, 1], ["예측: 병", "예측: 건강"])
ax.set_yticks([0, 1], ["실제: 병", "실제: 건강"])
ax.set_title(f"최종 모델 혼동행렬 (test, 임계값 {float(row['dis_threshold']):.2f})")
fig.tight_layout()
fig.savefig(f"{RES}/confusion_final.png", dpi=150)
plt.close(fig)

print("혼동행렬:", cm)
print(f"저장: {RES}/scoreboard_bar.png, {RES}/confusion_final.png")