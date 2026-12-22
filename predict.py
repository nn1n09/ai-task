"""
학습한 모델로 내 사진 진단하기

사용법 (터미널):
  python predict.py 사과잎.jpg
  python predict.py 사진1.jpg 사진2.jpg          # 여러 장
  python predict.py my_leaves/                    # 폴더 안 사진 전부
  python predict.py 사과잎.jpg --no-crop          # 가운데 자르기 대신 전체를 정사각형으로 맞춤 (잎이 잘릴 때)
  python predict.py 사과잎.jpg --ckpt checkpoints/resnet50_data_leaf_wd0.05_best.pt   # 다른 모델로

기본 모델: checkpoints/effnet_b0_data_leaf_bgaug0.5_best.pt (최종 모델: 배경 바꾸기 증강)

주의: 이 모델은 PlantVillage(잎 한 장, 회색·검은 단색 배경, 실험실 조명)로만 학습했습니다.
      휴대폰으로 찍은 실제 사진은 학습 때와 조건이 달라서 정확도가 크게 떨어질 수 있습니다.
      → 잎 한 장을 떼어 단색 배경(회색/검정 종이) 위에 놓고, 잎이 화면 가운데를 채우게 찍으면 학습 조건에 가깝습니다.
      또한 모델은 38개 클래스 중 하나를 무조건 고르므로, 잎이 아닌 사진을 넣어도 답을 냅니다.
"""
# 명령줄에 적은 사진 경로·옵션 읽기
import argparse
# 경로 도구
from pathlib import Path

# 딥러닝 계산
import torch
# 신경망 층
import torch.nn as nn
# 사진 열기, 회전 정보 반영, 정사각형 채우기
from PIL import Image, ImageOps
# 모델 구조, 사진 변환
from torchvision import models, transforms as T

# 프로젝트 폴더
ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "checkpoints" / "effnet_b0_data_leaf_bgaug0.5_best.pt"  # 최종 모델
# 정규화 값 (학습 때와 같음)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# 읽을 사진 확장자
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}

# 결과 옆에 붙일 한글 이름 (사과만 적어 둠)
KO = {  # 참고용 한글 이름 (사과)
    "Apple___Apple_scab": "사과 검은별무늬병",
    "Apple___Black_rot": "사과 검은썩음병(Black rot)",
    "Apple___Cedar_apple_rust": "사과 붉은별무늬병",
    "Apple___healthy": "사과 정상",
}


# 저장된 가중치로 모델 만들기
def load_model(ckpt_path, device):
    # 가중치 파일 읽기
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # 가중치 부분
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    # 클래스 이름 목록 (가중치 파일에 같이 저장돼 있음)
    classes = ckpt.get("classes") if isinstance(ckpt, dict) else None
    # 없으면 data_leaf/train 폴더 이름으로
    if not classes:  # 체크포인트에 클래스 목록이 없으면 학습 폴더에서 읽기
        tr = ROOT / "data_leaf" / "train"
        classes = sorted(p.name for p in tr.iterdir() if p.is_dir())
    # 모델 종류
    arch = (ckpt.get("arch") if isinstance(ckpt, dict) else None) or (
        "resnet50" if any(k.startswith("fc.") for k in sd) else "effnet_b0")
    # 클래스 수 38
    k = len(classes)

    # EfficientNet이면 빈 구조 + 마지막 층 38개
    if arch == "effnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, k)
    # ResNet50이면 빈 구조 + 마지막 층 38개
    elif arch == "resnet50":
        m = models.resnet50(weights=None)
        if "fc.1.weight" in sd:  # --dropout 으로 학습한 경우 (Dropout + Linear)
            m.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(m.fc.in_features, k))
        else:
            m.fc = nn.Linear(m.fc.in_features, k)
    else:
        raise SystemExit(f"모르는 모델 구조: {arch}")
    # 가중치 넣기
    m.load_state_dict(sd)
    # 평가 모드로 돌려주기
    return m.to(device).eval(), classes, arch


# 사진을 모델 입력으로 바꾸는 방법
def make_transform(no_crop):
    # --no-crop이면 잘리지 않게 가장자리를 채워 정사각형으로 만든 뒤 224로
    if no_crop:  # 사진 전체가 들어가도록 가장자리를 채워 정사각형으로 만든 뒤 축소
        def pad_square(img):
            w, h = img.size
            s = max(w, h)
            fill = tuple(int(v) for v in ImageOps.grayscale(img).resize((1, 1)).convert("RGB").getpixel((0, 0)))
            return ImageOps.pad(img, (s, s), color=fill)
        return T.Compose([T.Lambda(pad_square), T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    # 학습 때 valid/test 와 같은 처리
    # 기본: 학습 때 valid·test와 똑같이 256으로 줄이고 가운데 224
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


# 사진 열기
def open_image(path):
    # 아이폰 HEIC면 추가 라이브러리 필요
    if path.suffix.lower() == ".heic":
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            raise SystemExit("HEIC(아이폰 사진)는 'python -m pip install pillow-heif' 후 사용하거나, JPG로 내보내서 넣어 주세요.")
    img = Image.open(path)
    # 휴대폰 사진이 옆으로 누워 있지 않게 회전 정보 반영
    img = ImageOps.exif_transpose(img)  # 휴대폰 사진 회전 정보 반영
    return img.convert("RGB")


# 실행 순서
def main():
    ap = argparse.ArgumentParser()
    # 사진 파일 또는 폴더 (여러 개 가능)
    ap.add_argument("inputs", nargs="+", help="사진 파일 또는 폴더")
    # 쓸 모델 (기본: 최종 모델)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    # 상위 몇 개를 보여 줄지 (기본 3)
    ap.add_argument("--top", type=int, default=3)
    # 가운데 자르기 끄기
    ap.add_argument("--no-crop", action="store_true", help="가운데 자르기 없이 사진 전체 사용")
    args = ap.parse_args()

    # 진단할 사진 목록 모으기
    files = []
    for s in args.inputs:
        p = Path(s).expanduser()
        # 폴더면 안의 사진 전부
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        elif p.exists():
            files.append(p)
        else:
            print(f"[없음] {p}")
    if not files:
        raise SystemExit("진단할 사진이 없습니다.")

    # Mac GPU(mps) 또는 CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        raise SystemExit(f"모델 파일이 없습니다: {ckpt}\n  ls checkpoints 로 파일 이름을 확인하세요.")
    # 모델 불러오기
    model, classes, arch = load_model(ckpt, device)
    # 사진 변환 준비
    tf = make_transform(args.no_crop)
    print(f"모델: {arch} ({ckpt.name}) | 클래스 {len(classes)}개 | 전처리: {'전체(--no-crop)' if args.no_crop else '가운데 자르기'}\n")

    # 사진마다
    for f in files:
        try:
            # 사진을 열어 변환하고 배치 1장 모양으로
            x = tf(open_image(f)).unsqueeze(0).to(device)
        except Exception as e:
            print(f"[읽기 실패] {f.name}: {e}\n")
            continue
        with torch.no_grad():
            # 38개 클래스 확률
            prob = torch.softmax(model(x), dim=1)[0].cpu()
        # 확률이 가장 높은 3개
        top = torch.topk(prob, min(args.top, len(classes)))
        print(f"■ {f.name}")
        for rank, (pv, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
            c = classes[i]
            ko = f"  ({KO[c]})" if c in KO else ""
            # 순위, 클래스 이름, 확률 출력
            print(f"  {rank}. {c:45s} {pv * 100:5.1f}%{ko}")
        best_p, best_c = top.values[0].item(), classes[top.indices[0].item()]
        # 1위 확률이 50% 미만이면 믿기 어렵다고 경고
        if best_p < 0.5:
            print("  ⚠ 확신도가 낮습니다(50% 미만). 결과를 믿기 어렵습니다.")
        print()
    print("※ 학습 때 label smoothing을 써서, 확실한 경우에도 확률이 100%가 아닌 90% 안팎으로 나옵니다.")


if __name__ == "__main__":
    main()