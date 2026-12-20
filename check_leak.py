"""
현재 data/ 분할의 누수 점검
  1) 완전히 같은 이미지(MD5 동일)가 train과 valid/test에 동시에 있는지
  2) 파일명 뒤쪽의 촬영 번호(예: '___RS_HL 9159')가 겹치는지 → 같은 촬영 세션/같은 잎일 가능성 참고용
사용법:  python check_leak.py
"""
import hashlib
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"
SPLITS = ["train", "valid", "test"]


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


files = {s: [p for p in (ROOT / s).rglob("*") if p.is_file() and not p.name.startswith(".")] for s in SPLITS}
for s in SPLITS:
    print(f"{s}: {len(files[s])}장")

print("\n[1] 완전 중복(MD5) 검사 중... (몇 분 걸릴 수 있음)")
where = defaultdict(set)
for s in SPLITS:
    for p in files[s]:
        where[md5(p)].add(s)
dup_hashes = [h for h, ss in where.items() if len(ss) > 1]
cross = defaultdict(int)
for h in dup_hashes:
    ss = where[h]
    if "train" in ss and "test" in ss:
        cross["train-test"] += 1
    if "train" in ss and "valid" in ss:
        cross["train-valid"] += 1
    if "valid" in ss and "test" in ss:
        cross["valid-test"] += 1
print(f"  split 사이에 겹치는 완전 중복 이미지: {len(dup_hashes)}개  {dict(cross)}")

print("\n[2] 파일명 촬영 ID 겹침 (참고용)")
pat = re.compile(r"___(.+?)(?:_final_masked|_new30degFlipLR|_flipLR|_\d+deg)?\.\w+$", re.I)
ids = {s: set() for s in SPLITS}
for s in SPLITS:
    for p in files[s]:
        m = pat.search(p.name)
        if m:
            ids[s].add((p.parent.name, m.group(1).strip()))
for a, b in [("train", "test"), ("train", "valid")]:
    inter = ids[a] & ids[b]
    print(f"  {a}-{b} 촬영 ID 겹침: {len(inter)}개 (ID 수 {a} {len(ids[a])} / {b} {len(ids[b])})")
print("\n※ [2]가 0이어도 같은 잎을 다른 번호로 여러 번 찍은 경우는 못 잡습니다. 정확한 검증은 split_by_leaf.py로.")