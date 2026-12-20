"""
PlantVillage 분류 학습 (EfficientNet-B0 / ResNet50)

학습 순서
  1단계: backbone 고정 + 분류 헤드 학습
  2단계: 전체 모델 fine-tuning
  3단계: Valid Macro-F1 최고 가중치 복원
  4단계: Test 데이터 최종 평가 (선택)

사용법
  python train.py --model effnet_b0 --smoke
  python train.py --model effnet_b0
  python train.py --model resnet50

주요 옵션
  --dropout 0.3
  --weight-decay 0.05
  --train-eval-n 4000
  --skip-test
  --tag experiment1
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

from pre import get_loaders, class_weights, eval_tf


ROOT = Path(__file__).resolve().parent


# ─────────────────────────────────────────────
# 1. 실행 환경 및 재현성
# ─────────────────────────────────────────────

def set_seed(seed):
    """Python, NumPy, PyTorch의 난수 시드를 설정한다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # CUDA 연산의 재현성을 높인다.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ─────────────────────────────────────────────
# 2. 모델 생성
# ─────────────────────────────────────────────

def build_model(name, num_classes, pretrained=True, dropout=None):
    """
    dropout=None이면 모델의 기본 dropout을 유지한다.
    EfficientNet-B0 기본 dropout=0.2, ResNet50 기본 dropout 없음.
    """
    if name == "effnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        if dropout is not None:
            model.classifier[0].p = dropout

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )
        head = model.classifier

    elif name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)

        if dropout is None:
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        else:
            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(model.fc.in_features, num_classes)
            )

        head = model.fc

    else:
        raise ValueError(f"지원하지 않는 모델: {name}")

    return model, head


def set_backbone_trainable(model, head, trainable):
    """백본의 gradient 계산 여부를 설정하고 분류 헤드는 항상 학습 가능하게 둔다."""
    for param in model.parameters():
        param.requires_grad = trainable

    for param in head.parameters():
        param.requires_grad = True


# ─────────────────────────────────────────────
# 3. 평가 지표
# ─────────────────────────────────────────────

def macro_f1(conf):
    """
    혼동행렬(행=정답, 열=예측)을 이용해 Macro-F1을 계산한다.
    클래스별 F1을 동일한 비중으로 평균한다.
    """
    tp = conf.diag().float()

    precision = tp / conf.sum(0).clamp(min=1)
    recall = tp / conf.sum(1).clamp(min=1)

    f1 = (
        2 * precision * recall
        / (precision + recall).clamp(min=1e-12)
    )

    return f1.mean().item(), precision, recall, f1


# ─────────────────────────────────────────────
# 4. Epoch 실행
# ─────────────────────────────────────────────

def run_epoch(
    model,
    head,
    loader,
    device,
    num_classes,
    criterion,
    optimizer=None,
    max_batches=None,
    freeze_backbone=False
):
    """
    optimizer가 전달되면 학습, 전달되지 않으면 평가한다.

    freeze_backbone=True인 헤드 학습 단계에서는
    백본을 eval 모드로 두어 BatchNorm running statistics가
    업데이트되지 않도록 한다. 분류 헤드는 train 모드로 유지한다.
    """
    is_train = optimizer is not None

    if is_train:
        model.train()

        if freeze_backbone:
            # 백본의 BatchNorm 및 기타 학습 모듈을 평가 모드로 고정
            model.eval()

            # 분류 헤드의 Dropout은 학습 모드로 유지
            head.train()
    else:
        model.eval()

    conf = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.long
    )

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(is_train):
        for batch_idx, (images, labels) in enumerate(loader):

            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = outputs.argmax(dim=1).detach().cpu()
            targets = labels.detach().cpu()

            indices = targets * num_classes + predictions

            conf += torch.bincount(
                indices,
                minlength=num_classes ** 2
            ).view(num_classes, num_classes)

    if total_samples == 0:
        raise RuntimeError("평가 또는 학습에 사용된 데이터가 없습니다.")

    accuracy = conf.diag().sum().item() / total_samples
    f1 = macro_f1(conf)[0]

    return (
        total_loss / total_samples,
        accuracy,
        f1,
        conf
    )


# ─────────────────────────────────────────────
# 5. 결과 파일 이름
# ─────────────────────────────────────────────

def make_result_tag(args):
    """서로 다른 주요 실험 설정이 같은 결과 파일을 덮어쓰지 않도록 이름을 구성한다."""
    tag = args.model

    if args.data_dir != "data":
        tag += "_" + Path(args.data_dir).name

    if args.dropout is not None:
        tag += f"_do{args.dropout:g}"

    if args.weight_decay != 1e-4:
        tag += f"_wd{args.weight_decay:g}"

    if args.seed != 42:
        tag += f"_seed{args.seed}"

    if args.epochs_head != 3 or args.epochs_ft != 12:
        tag += f"_ep{args.epochs_head}-{args.epochs_ft}"

    if args.patience != 3:
        tag += f"_pat{args.patience}"

    if args.batch_size != 32:
        tag += f"_bs{args.batch_size}"

    if args.train_eval_n != 4000:
        tag += f"_teval{args.train_eval_n}"

    if not args.pretrained:
        tag += "_scratch"

    if args.tag:
        tag += "_" + args.tag

    if args.smoke:
        tag += "_smoke"

    return tag


# ─────────────────────────────────────────────
# 6. 메인 학습
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="effnet_b0",
        choices=["effnet_b0", "resnet50"]
    )

    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-ft", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--data-dir",
        default="data",
        help="train/valid/test 폴더가 있는 위치"
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="에폭당 5배치만 실행해 코드 동작을 확인"
    )

    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="분류 헤드 dropout. 미지정 시 모델 기본값 사용"
    )

    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument(
        "--train-eval-n",
        type=int,
        default=4000,
        help="증강 없이 평가할 train 이미지 수 (0=평가 안 함)"
    )

    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Test 평가 생략"
    )

    parser.add_argument("--tag", default="", help="실험 구분용 이름")

    args = parser.parse_args()

    # 입력값 검증
    if args.epochs_head < 0 or args.epochs_ft < 0:
        parser.error("Epoch 수는 0 이상이어야 합니다.")

    if args.epochs_head + args.epochs_ft == 0:
        parser.error("Head 또는 Fine-tuning Epoch를 1 이상 설정해야 합니다.")

    if args.patience < 1:
        parser.error("patience는 1 이상이어야 합니다.")

    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size는 1 이상, workers는 0 이상이어야 합니다.")

    if args.train_eval_n < 0:
        parser.error("train-eval-n은 0 이상이어야 합니다.")

    if args.dropout is not None and not (0 <= args.dropout < 1):
        parser.error("dropout은 0 이상 1 미만이어야 합니다.")

    if args.weight_decay < 0:
        parser.error("weight-decay는 0 이상이어야 합니다.")

    set_seed(args.seed)

    device = get_device()
    max_batches = 5 if args.smoke else None

    if args.smoke:
        args.epochs_head = 1
        args.epochs_ft = 1

    data_root = ROOT / args.data_dir

    if not data_root.is_dir():
        parser.error(f"데이터 폴더를 찾을 수 없습니다: {data_root}")

    # ── 데이터 로더 ──
    train_loader, valid_loader, test_loader, classes = get_loaders(
        args.batch_size,
        args.workers,
        data_root
    )

    num_classes = len(classes)

    if num_classes < 2:
        raise RuntimeError("분류 학습에는 최소 2개 이상의 클래스가 필요합니다.")

    # ── 모델 및 손실 함수 ──
    model, head = build_model(
        args.model,
        num_classes,
        args.pretrained,
        args.dropout
    )

    model.to(device)

    weights = class_weights(train_loader.dataset).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=0.1
    )

    # ── 저장 폴더 ──
    checkpoint_dir = ROOT / "checkpoints"
    result_dir = ROOT / "results"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    tag = make_result_tag(args)

    best_path = checkpoint_dir / f"{tag}_best.pt"
    summary_path = result_dir / f"{tag}_summary.json"

    # ── 증강 없는 Train 평가 로더 ──
    train_eval_loader = None

    if args.train_eval_n > 0:
        train_plain = datasets.ImageFolder(
            data_root / "train",
            transform=eval_tf
        )

        if train_plain.classes != list(classes):
            raise RuntimeError(
                "Train 평가 데이터의 클래스 순서가 학습 데이터와 다릅니다."
            )

        generator = torch.Generator().manual_seed(args.seed)

        sample_count = min(
            args.train_eval_n,
            len(train_plain)
        )

        indices = torch.randperm(
            len(train_plain),
            generator=generator
        )[:sample_count].tolist()

        train_eval_loader = DataLoader(
            Subset(train_plain, indices),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            persistent_workers=args.workers > 0
        )

    num_params = sum(
        param.numel()
        for param in model.parameters()
    )

    print("\n========== 학습 설정 ==========")
    print(f"데이터: {args.data_dir}")
    print(f"장치: {device}")
    print(f"모델: {args.model}")
    print(f"파라미터: {num_params / 1e6:.2f}M")
    print(f"클래스 수: {num_classes}")
    print(f"Dropout: {'모델 기본값' if args.dropout is None else args.dropout}")
    print(f"Weight decay: {args.weight_decay:g}")
    print(f"Train 평가 이미지: {args.train_eval_n}")
    print(f"결과 이름: {tag}")
    print("================================\n")

    # ── 학습 단계 설정 ──
    stages = [
        ("head", args.epochs_head, 1e-3, False),
        ("finetune", args.epochs_ft, 1e-4, True)
    ]

    history = []

    best_f1 = -1.0
    best_epoch = None
    best_stage = None

    # ─────────────────────────────────────────
    # Head 학습 → Fine-tuning
    # ─────────────────────────────────────────

    for stage, epochs, learning_rate, full_train in stages:

        if epochs == 0:
            continue

        set_backbone_trainable(
            model,
            head,
            full_train
        )

        optimizer = torch.optim.AdamW(
            [
                param
                for param in model.parameters()
                if param.requires_grad
            ],
            lr=learning_rate,
            weight_decay=args.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs
        )

        # Early stopping은 Fine-tuning 단계에서만 적용
        bad_epochs = 0

        print(f"\n===== {stage.upper()} 시작 =====")
        print(f"Epoch: {epochs} | LR: {learning_rate:g}")

        for epoch in range(1, epochs + 1):

            start_time = time.time()

            # Train
            train_result = run_epoch(
                model=model,
                head=head,
                loader=train_loader,
                device=device,
                num_classes=num_classes,
                criterion=criterion,
                optimizer=optimizer,
                max_batches=max_batches,
                freeze_backbone=not full_train
            )

            # Valid
            valid_result = run_epoch(
                model=model,
                head=head,
                loader=valid_loader,
                device=device,
                num_classes=num_classes,
                criterion=criterion,
                max_batches=max_batches
            )

            # 증강 없는 Train 평가
            train_eval_result = None

            if train_eval_loader is not None:
                train_eval_result = run_epoch(
                    model=model,
                    head=head,
                    loader=train_eval_loader,
                    device=device,
                    num_classes=num_classes,
                    criterion=criterion,
                    max_batches=max_batches
                )

            scheduler.step()

            elapsed = time.time() - start_time

            train_loss, train_acc, train_f1 = train_result[:3]
            valid_loss, valid_acc, valid_f1 = valid_result[:3]

            row = {
                "stage": stage,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_f1": train_f1,
                "train_eval_acc": (
                    train_eval_result[1]
                    if train_eval_result is not None else None
                ),
                "train_eval_f1": (
                    train_eval_result[2]
                    if train_eval_result is not None else None
                ),
                "val_loss": valid_loss,
                "val_acc": valid_acc,
                "val_f1": valid_f1,
                "lr": optimizer.param_groups[0]["lr"],
                "sec": elapsed
            }

            history.append(row)

            train_eval_text = (
                f" | train(증강X) F1 {train_eval_result[2]:.4f}"
                if train_eval_result is not None
                else ""
            )

            print(
                f"[{stage} {epoch}/{epochs}] "
                f"train loss {train_loss:.4f} "
                f"acc {train_acc:.4f} "
                f"F1 {train_f1:.4f}"
                f"{train_eval_text} | "
                f"valid loss {valid_loss:.4f} "
                f"acc {valid_acc:.4f} "
                f"macro-F1 {valid_f1:.4f} | "
                f"{elapsed:.1f}s"
            )

            # ── 최고 Valid Macro-F1 모델 저장 ──
            if valid_f1 > best_f1:
                best_f1 = valid_f1
                best_epoch = epoch
                best_stage = stage
                bad_epochs = 0

                torch.save(
                    {
                        "model": model.state_dict(),
                        "classes": list(classes),
                        "arch": args.model,
                        "dropout": args.dropout,
                        "best_val_f1": best_f1,
                        "best_epoch": best_epoch,
                        "best_stage": best_stage,
                        "args": vars(args)
                    },
                    best_path
                )

                print(f"  → 최고 모델 저장 (Valid Macro-F1: {best_f1:.4f})")

            else:
                if stage == "finetune":
                    bad_epochs += 1

                    print(
                        f"  → 개선 없음: "
                        f"{bad_epochs}/{args.patience}"
                    )

                    if bad_epochs >= args.patience:
                        print(
                            f"Early stopping: "
                            f"Valid Macro-F1이 {args.patience}회 연속 개선되지 않음"
                        )
                        break

    # ─────────────────────────────────────────
    # 최고 성능 가중치 복원
    # ─────────────────────────────────────────

    if not best_path.exists():
        raise RuntimeError("저장된 최고 모델이 없습니다. 학습 기록을 확인하세요.")

    checkpoint = torch.load(
        best_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    print("\n========== 학습 완료 ==========")
    print(f"최고 Valid Macro-F1: {best_f1:.4f}")
    print(f"최고 성능 단계: {best_stage}")
    print(f"최고 성능 Epoch: {best_epoch}")
    print(f"최고 모델 복원: {best_path.name}")

    # ─────────────────────────────────────────
    # Test 평가
    # ─────────────────────────────────────────

    test_acc = None
    test_f1 = None

    # Smoke는 일부 배치만 실행하므로 Test 성능을 산출하지 않는다.
    if args.skip_test or args.smoke:
        reason = "Smoke Test에서는 일부 배치만 실행하므로" if args.smoke else "옵션에 따라"
        print(f"\nTest 평가 생략: {reason} Test 평가를 수행하지 않습니다.")

    else:
        test_result = run_epoch(
            model=model,
            head=head,
            loader=test_loader,
            device=device,
            num_classes=num_classes,
            criterion=criterion
        )

        test_loss, test_acc, test_f1, conf = test_result

        _, precision, recall, f1_scores = macro_f1(conf)

        print(
            f"\nTEST | "
            f"loss {test_loss:.4f} | "
            f"accuracy {test_acc:.4f} | "
            f"macro-F1 {test_f1:.4f}"
        )

        # 클래스별 평가 결과
        per_class_path = result_dir / f"{tag}_per_class.csv"

        with open(
            per_class_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "class",
                "precision",
                "recall",
                "f1",
                "support"
            ])

            for i, class_name in enumerate(classes):
                writer.writerow([
                    class_name,
                    f"{precision[i].item():.4f}",
                    f"{recall[i].item():.4f}",
                    f"{f1_scores[i].item():.4f}",
                    int(conf[i].sum().item())
                ])

        # 혼동행렬
        confusion_path = result_dir / f"{tag}_confusion.csv"

        with open(
            confusion_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([""] + list(classes))

            for i, class_name in enumerate(classes):
                writer.writerow(
                    [class_name]
                    + [int(value) for value in conf[i].tolist()]
                )

        worst_classes = sorted(
            range(num_classes),
            key=lambda i: f1_scores[i].item()
        )[:5]

        print(
            "F1 낮은 클래스 5개: "
            + ", ".join(
                f"{classes[i]} {f1_scores[i].item():.3f}"
                for i in worst_classes
            )
        )

    # ─────────────────────────────────────────
    # 학습 결과 JSON 저장
    # ─────────────────────────────────────────

    summary = {
        "args": vars(args),
        "params_M": num_params / 1e6,
        "best_val_f1": best_f1,
        "best_epoch": best_epoch,
        "best_stage": best_stage,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "history": history
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== 저장 완료 ==========")
    print(f"최고 모델: {best_path.relative_to(ROOT)}")
    print(f"학습 기록: {summary_path.relative_to(ROOT)}")

    if not args.skip_test and not args.smoke:
        print(f"클래스별 결과: results/{tag}_per_class.csv")
        print(f"혼동행렬: results/{tag}_confusion.csv")

    print("================================")


if __name__ == "__main__":
    main()
