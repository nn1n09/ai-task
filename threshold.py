"""
4차시: 임계값을 옮겨 정밀도·재현율 보기

모델이 내는 확률에 기준선(임계값)을 정해 두 가지 실제 상황을 판단:
 A) 병 탐지 (스마트팜 경보)
    '병일 확률' = 1 − (건강 클래스 확률의 합). 이 값이 임계값 이상이면 "병" 경보.
    임계값 선택: 비용 = 놓침 수 × miss_cost + 헛경보 수 가 가장 작은 값 (놓침이 더 위험하므로 비용을 크게)
    - 재현율 = 실제 병든 잎 중 경보를 울린 비율 (놓치면 안 됨)
    - 정밀도 = 경보 중 실제로 병든 잎의 비율 (헛경보가 적을수록 높음)
 B) 사람 확인 (확신도가 낮으면 사람에게 넘김)
    확신도(가장 높은 클래스 확률) < 임계값 → "사람 확인"으로 넘김
    - 자동 판정 비율 = 사람 없이 처리한 사진 비율
    - 자동 판정 정확도 = 사람 없이 처리한 사진의 정확도
    - 오답 걸러냄 = 전체 오답 중 사람에게 넘어간 비율

임계값은 valid로 정하고(수업 원칙), test에는 정해진 값을 그대로 적용만 함.
사용법:
  python threshold.py                         # data_leaf 모델 전부, valid로 임계값 결정
  python threshold.py --miss-cost 10 --target-acc 0.9995 --target-catch 0.8
  python threshold.py --with-test             # 5차시: valid로 정한 임계값을 test에 적용
  python threshold.py --prior-correct         # 클래스 가중치로 생긴 확신도 왜곡을 되돌린 뒤 분석
출력: results/threshold_curves.png, results/threshold_sweep.csv, results/threshold_choice.csv
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from torch.utils.data import DataLoader
from torchvision import datasets

from evaluate import build_from_state, get_device, load_checkpoint
from pre import eval_tf

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
for fn in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(f.name == fn for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fn
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
TS = np.round(np.arange(0, 1.0001, 0.01), 2)


def short(name):
    s = name.replace("_data_leaf", "").replace("effnet_b0", "EffNet").replace("resnet50", "ResNet50")
    return s.replace("_bgaug0.5", "+배경증강").replace("_wd0.05", " wd0.05").replace("_", " ")


@torch.no_grad()
def probs(model, ds, device, bs, workers):
    model.eval()
    out = []
    for x, _ in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        out.append(torch.softmax(model(x.to(device)), 1).cpu())
    return torch.cat(out).numpy()


def sweep(P, y, healthy_idx):
    is_dis = ~np.isin(y, healthy_idx)
    p_dis = 1 - P[:, healthy_idx].sum(1)
    conf, pred = P.max(1), P.argmax(1)
    wrong = pred != y
    rows = []
    for t in TS:
        alarm = p_dis >= t
        tp, fp, fn = int((alarm & is_dis).sum()), int((alarm & ~is_dis).sum()), int((~alarm & is_dis).sum())
        auto = conf >= t
        rows.append(dict(threshold=float(t),
                         dis_precision=tp / max(tp + fp, 1), dis_recall=tp / max(tp + fn, 1),
                         missed=fn, false_alarm=fp,
                         coverage=float(auto.mean()),
                         auto_acc=float((~wrong[auto]).mean()) if auto.any() else 1.0,
                         flagged=int((~auto).sum()),
                         errors_caught=float((wrong & ~auto).sum() / wrong.sum()) if wrong.any() else 1.0,
                         errors_left=int((wrong & auto).sum())))
    return rows


def choose(rows, miss_cost, target_acc, target_catch):
    """병 탐지: 비용(놓침×miss_cost + 헛경보) 최소. 최소 비용 구간이 넓으면 그 구간의 가운데(가장 안정적)를 고름.
    사람 확인: (1) 자동 판정 정확도 목표를 만족하는 가장 낮은 임계값, (2) 오답 걸러냄 목표를 만족하는 가장 낮은 임계값"""
    cost = [r["missed"] * miss_cost + r["false_alarm"] for r in rows]
    best = min(cost)
    tied = [r["threshold"] for r, c in zip(rows, cost) if c == best]
    t_dis = tied[len(tied) // 2]
    ok_a = [r for r in rows if r["auto_acc"] >= target_acc]
    t_acc = min(ok_a, key=lambda r: r["threshold"])["threshold"] if ok_a else 1.0
    ok_c = [r for r in rows if r["errors_caught"] >= target_catch]
    t_catch = min(ok_c, key=lambda r: r["threshold"])["threshold"] if ok_c else 1.0
    return t_dis, t_acc, t_catch


def at(rows, t):
    return min(rows, key=lambda r: abs(r["threshold"] - t))


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*")
    ap.add_argument("--data-dir", default="data_leaf")
    ap.add_argument("--miss-cost", type=float, default=10, help="병 탐지: 병 놓침 1건 = 헛경보 몇 건의 손해인가")
    ap.add_argument("--target-acc", type=float, default=0.9995, help="사람 확인 기준1: 자동 판정이 지켜야 할 최소 정확도")
    ap.add_argument("--target-catch", type=float, default=0.8, help="사람 확인 기준2: 사람에게 넘겨 걸러낼 오답 비율")
    ap.add_argument("--with-test", action="store_true", help="valid로 정한 임계값을 test에 적용 (5차시)")
    ap.add_argument("--prior-correct", action="store_true",
                    help="클래스 가중치로 기울어진 확률을 되돌림: 확률 × train 클래스 장수 → 다시 합 1로 (재학습 없음)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    ckpts = [Path(c) for c in args.ckpt] if args.ckpt else sorted(
        p for p in (ROOT / "checkpoints").glob(f"*{data_dir.name}*_best.pt") if "_smoke" not in p.name)
    if not ckpts:
        raise SystemExit("평가할 가중치가 없습니다.")
    splits = ["valid"] + (["test"] if args.with_test else [])
    dsets = {sp: datasets.ImageFolder(data_dir / sp, transform=eval_tf) for sp in splits}
    classes = dsets["valid"].classes
    healthy = [i for i, c in enumerate(classes) if c.endswith("healthy")]
    ys = {sp: np.array(dsets[sp].targets) for sp in splits}
    device = get_device()
    RES.mkdir(exist_ok=True)
    tag = "_prior" if args.prior_correct else ""
    prior = None
    if args.prior_correct:
        cnt = np.array([sum(1 for f in (data_dir / "train" / c).iterdir() if not f.name.startswith(".")) for c in classes], float)
        prior = cnt / cnt.sum()
        print(f"[확률 보정] 확률 × train 클래스 비율 (최소 {cnt.min():.0f}장 ~ 최대 {cnt.max():.0f}장)")
    print(f"valid {len(ys['valid'])}장 (병 {int((~np.isin(ys['valid'], healthy)).sum())} / 건강 "
          f"{int(np.isin(ys['valid'], healthy).sum())}) | 병 놓침 비용 = 헛경보 {args.miss_cost:g}건 | "
          f"사람 확인 목표: 자동 정확도 ≥ {args.target_acc} 또는 오답 {args.target_catch:.0%} 걸러내기\n")

    sweeps, choices, sweep_rows = {}, [], []
    for ck in ckpts:
        name = ck.name.replace("_best.pt", "")
        state, meta = load_checkpoint(ck)
        model, arch = build_from_state(state, meta.get("arch"), len(classes))
        model.to(device)
        res = {}
        for sp in splits:
            P = probs(model, dsets[sp], device, args.batch_size, args.workers)
            if prior is not None:
                acc_raw = float((P.argmax(1) == ys[sp]).mean())
                P = P * prior
                P = P / P.sum(1, keepdims=True)
                if sp == "valid":
                    print(f"  ({short(name)}) 보정 전후 valid 정확도: {acc_raw:.4f} → {float((P.argmax(1) == ys[sp]).mean()):.4f}")
            res[sp] = sweep(P, ys[sp], healthy)
        sweeps[name] = res["valid"]
        t_dis, t_rev, t_catch = choose(res["valid"], args.miss_cost, args.target_acc, args.target_catch)
        for sp in splits:
            d, r, c = at(res[sp], t_dis), at(res[sp], t_rev), at(res[sp], t_catch)
            choices.append(dict(model=name, split=sp, dis_threshold=t_dis, dis_recall=d["dis_recall"],
                                dis_precision=d["dis_precision"], missed=d["missed"], false_alarm=d["false_alarm"],
                                review_threshold=t_rev, coverage=r["coverage"], auto_acc=r["auto_acc"],
                                flagged=r["flagged"], errors_caught=r["errors_caught"], errors_left=r["errors_left"],
                                catch_threshold=t_catch, catch_flagged=c["flagged"], catch_coverage=c["coverage"],
                                catch_errors_caught=c["errors_caught"], catch_errors_left=c["errors_left"]))
            for row in res[sp]:
                sweep_rows.append(dict(model=name, split=sp, **row))
        v = res["valid"]
        print(f"■ {short(name)}")
        print(f"  [병 탐지]   기본 0.50: 재현율 {at(v, .5)['dis_recall']:.4f} 정밀도 {at(v, .5)['dis_precision']:.4f} "
              f"(놓침 {at(v, .5)['missed']}, 헛경보 {at(v, .5)['false_alarm']})")
        d = at(v, t_dis)
        print(f"              선택 {t_dis:.2f}: 재현율 {d['dis_recall']:.4f} 정밀도 {d['dis_precision']:.4f} "
              f"(놓침 {d['missed']}, 헛경보 {d['false_alarm']})")
        r = at(v, t_rev)
        print(f"  [사람 확인 ①정확도 {args.target_acc}] 임계값 {t_rev:.2f}: 자동 판정 {r['coverage']:.1%} | "
              f"사람에게 {r['flagged']}장 | 오답 걸러냄 {r['errors_caught']:.0%} (남은 오답 {r['errors_left']})")
        c = at(v, t_catch)
        print(f"  [사람 확인 ②오답 {args.target_catch:.0%} 걸러내기] 임계값 {t_catch:.2f}: 자동 판정 {c['coverage']:.1%} | "
              f"사람에게 {c['flagged']}장 | 오답 걸러냄 {c['errors_caught']:.0%} (남은 오답 {c['errors_left']})")
        if args.with_test:
            dt, rt, ct = at(res["test"], t_dis), at(res["test"], t_rev), at(res["test"], t_catch)
            print(f"  → test 적용: 병 놓침 {dt['missed']}·헛경보 {dt['false_alarm']} | "
                  f"①자동 {rt['coverage']:.1%} 정확도 {rt['auto_acc']:.4f} | ②사람에게 {ct['flagged']}장, 오답 걸러냄 {ct['errors_caught']:.0%}")
        print()

    for fname, rows in [(f"threshold_sweep{tag}.csv", sweep_rows), (f"threshold_choice{tag}.csv", choices)]:
        with open(RES / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ── 그래프 (valid): 모델별 작은 그래프 2줄 ──
    names = list(sweeps)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 6.4), squeeze=False, sharex=True)
    C_MISS, C_FA, C_FLAG, C_LEFT = "#f47230", "#257de0", "#257de0", "#f47230"
    for j, name in enumerate(names):
        rows = sweeps[name]
        ch = next(x for x in choices if x["model"] == name and x["split"] == "valid")
        t = [r["threshold"] for r in rows]
        # 위: 병 탐지 — 놓침 vs 헛경보
        ax = axes[0][j]
        style(ax)
        ax.plot(t, [r["missed"] for r in rows], color=C_MISS, lw=2, label="병 놓침")
        ax.plot(t, [r["false_alarm"] for r in rows], color=C_FA, lw=2, ls=(0, (4, 2)), label="헛경보")
        ax.axvline(ch["dis_threshold"], color=INK, lw=1)
        ax.text(ch["dis_threshold"], 19.5, f" {ch['dis_threshold']:.2f}\n 놓침 {ch['missed']}·헛경보 {ch['false_alarm']}",
                fontsize=8, color=INK, va="top")
        ax.set_ylim(-0.5, 20)
        ax.set_title(short(name), loc="left", fontsize=10.5, color=INK)
        if j == 0:
            ax.set_ylabel("A) 병 탐지: 장수 (0~20만 표시)", color=MUTED, fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="center left")
        # 아래: 사람 확인 — 사람에게 넘긴 비율 vs 남은 오답
        ax = axes[1][j]
        style(ax)
        ax.plot(t, [r["flagged"] / len(ys["valid"]) * 100 for r in rows], color=C_FLAG, lw=2, label="사람에게 넘김 (%)")
        n_err = rows[0]["errors_left"]  # 임계값 0 = 전부 자동 판정 → 남은 오답 = 전체 오답
        ax.plot(t, [r["errors_left"] / max(n_err, 1) * 100 for r in rows], color=C_LEFT, lw=2, ls=(0, (4, 2)),
                label="남은 오답 (전체 오답 대비 %)")
        ax.axvline(ch["catch_threshold"], color=INK, lw=1)
        ax.text(ch["catch_threshold"], 98, f" {ch['catch_threshold']:.2f}\n 사람 {ch['catch_flagged']}장\n 오답 {ch['catch_errors_caught']:.0%} 걸러냄",
                fontsize=8, color=INK, va="top")
        ax.set_ylim(-2, 102)
        ax.set_xlabel("임계값", color=MUTED, fontsize=9)
        if j == 0:
            ax.set_ylabel(f"B) 사람 확인 (%) — 오답 {args.target_catch:.0%} 걸러내기", color=MUTED, fontsize=9)
            ax.legend(frameon=False, fontsize=8.5, loc="center left")
    fig.text(0.01, 0.005, f"valid 기준. 세로선 = 선택된 임계값 (A: 놓침 비용 = 헛경보 {args.miss_cost:g}건으로 총비용 최소, "
             f"B: 오답 {args.target_catch:.0%}를 걸러내는 가장 낮은 임계값).\n모델마다 오답 수가 달라 B의 '남은 오답 %' 분모가 다름.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(RES / f"threshold_curves{tag}.png", dpi=150)
    print(f"저장: results/threshold_curves{tag}.png, results/threshold_sweep{tag}.csv, results/threshold_choice{tag}.csv")
    print("※ label smoothing(0.1)으로 학습해 확률이 전체적으로 낮게 나옴(최대 약 0.9) → 임계값 숫자 자체보다 결과(놓침·헛경보·자동 비율)로 판단")


if __name__ == "__main__":
    main()