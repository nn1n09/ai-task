import random, shutil
from pathlib import Path

SEED, RATIOS = 42, (0.70, 0.15, 0.15)
root = Path("data")
src = next(p for p in (root / "raw").rglob("color") if p.is_dir())
random.seed(SEED)

for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
    files = sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.shuffle(files)
    n = len(files); n_tr = int(n * RATIOS[0]); n_va = int(n * RATIOS[1])
    parts = {"train": files[:n_tr], "valid": files[n_tr:n_tr + n_va], "test": files[n_tr + n_va:]}
    for name, fs in parts.items():
        out = root / name / cls_dir.name
        out.mkdir(parents=True, exist_ok=True)
        for f in fs:
            shutil.copy2(f, out / f.name)
    print(f"{cls_dir.name:50s} train {n_tr:5d} | valid {n_va:4d} | test {n - n_tr - n_va:4d}")
