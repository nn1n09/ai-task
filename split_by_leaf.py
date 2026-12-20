"""
공식 잎(leaf) 단위 분할 → data_leaf/{train,valid,test}/<클래스>/

- PlantVillage 공식 저장소(mohanty/PlantVillage, Hugging Face)의 분할 목록 color_train.txt / color_test.txt 를 받아서
  이미 받아 둔 data/raw/.../color 이미지를 그 목록대로 나눔.
  공식 목록은 같은 잎의 사진이 train과 test에 동시에 들어가지 않도록 나뉘어 있음.
- test  = 공식 test 목록 그대로 (최종 평가용, 잎 단위로 분리됨)
- valid = 공식 train 목록에서 클래스별 15% 무작위 추출 (early stopping/모델 선택용)
  ※ 목록에 잎 ID가 없어서 valid는 이미지 단위로 뽑음 → valid 점수는 약간 낙관적일 수 있음. test 결과에는 영향 없음.

사용법:  python split_by_leaf.py
"""
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data_leaf"
REPO = "mohanty/PlantVillage"
SEED, VALID_RATIO = 42, 0.15
PATH_RE = re.compile(r"color/([^/|\t]+)/([^/|\t]+?\.(?:jpe?g|png))", re.I)

# 1) 공식 분할 목록 받기
files = list_repo_files(REPO, repo_type="dataset")
def fetch(name):
    cands = [f for f in files if f.endswith(name)]
    if not cands:
        raise SystemExit(f"{name} 을(를) 저장소에서 찾지 못했습니다. 저장소 파일: {files[:30]}")
    return Path(hf_hub_download(REPO, cands[0], repo_type="dataset"))

lists = {}
for split, name in [("train", "color_train.txt"), ("test", "color_test.txt")]:
    lines = fetch(name).read_text(encoding="utf-8", errors="ignore").splitlines()
    print(f"{name}: {len(lines)}줄  예시: {lines[0][:120]!r}")
    entries = []
    for ln in lines:
        m = PATH_RE.search(ln)
        if m:
            entries.append((m.group(1).strip(), m.group(2).strip()))
    lists[split] = entries
    print(f"  → 경로 인식 {len(entries)}개")
if not lists["train"] or not lists["test"]:
    raise SystemExit("목록에서 이미지 경로를 인식하지 못했습니다. 위 '예시' 줄을 Claude에게 보내 주세요.")

# 2) 로컬 원본 이미지 찾기 (Kaggle에서 받은 data/raw/.../color)
src = next((p for p in (ROOT / "data" / "raw").rglob("color") if p.is_dir()), None)
if src is None:
    raise SystemExit("data/raw 아래에서 color 폴더를 찾지 못했습니다.")
local, n_local = {}, 0
for p in src.rglob("*"):
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        n_local += 1
        local[(p.parent.name, p.name)] = p
        local.setdefault((p.parent.name.lower(), p.name.lower()), p)
print(f"\n로컬 color 이미지: {n_local}장 ({src})")

def resolve(cls, fname):
    return local.get((cls, fname)) or local.get((cls.lower(), fname.lower()))

# 3) 공식 train → train/valid (클래스별 15%), 공식 test → test
rng = random.Random(SEED)
by_class = defaultdict(list)
for cls, fname in lists["train"]:
    by_class[cls].append(fname)
assign = []
for cls, names in sorted(by_class.items()):
    names = sorted(set(names))
    rng.shuffle(names)
    n_va = max(1, int(len(names) * VALID_RATIO))
    assign += [("valid", cls, f) for f in names[:n_va]] + [("train", cls, f) for f in names[n_va:]]
assign += [("test", cls, f) for cls, f in sorted(set(lists["test"]))]

if OUT.exists():
    shutil.rmtree(OUT)  # 다시 실행해도 섞이지 않도록 초기화
missing, counts = [], defaultdict(Counter)
for split, cls, fname in assign:
    p = resolve(cls, fname)
    if p is None:
        missing.append(f"{cls}/{fname}")
        continue
    out = OUT / split / p.parent.name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, out / p.name)
    counts[p.parent.name][split] += 1

for cls in sorted(counts):
    c = counts[cls]
    print(f"{cls:50s} train {c['train']:5d} | valid {c['valid']:4d} | test {c['test']:4d}")
tot = Counter()
for c in counts.values():
    tot.update(c)
print(f"\n합계: train {tot['train']} | valid {tot['valid']} | test {tot['test']}  → {OUT.name}/")
print(f"로컬에서 못 찾은 이미지: {len(missing)}개" + (f"  예: {missing[:3]}" if missing else ""))