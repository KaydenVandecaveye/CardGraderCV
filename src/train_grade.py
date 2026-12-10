"""Train GradeNet on the processed card/corner crops.

Runs anywhere PyTorch does: NVIDIA GPU (CUDA, e.g. Colab or a cloud VM), Apple Silicon
GPU (MPS) or CPU. From the repo root:

    python src/train_grade.py                      # full training
    python src/train_grade.py --limit 64 --epochs 1   # quick smoke test
    python src/train_grade.py --eval-test          # also score the test set at the end

Outputs go to runs/<timestamp>/: log.csv, best.pt, metrics.json.
"""

import argparse
import csv
import json
import math
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from grade_data import NUM_CLASSES, CardGradeDataset, load_splits
from grade_model import GradeNet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data", help="folder with crop_results.csv, "
                   "updated_cert_results.csv and images/processed/")
    p.add_argument("--out", default="runs")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=16, help="listings per batch")
    p.add_argument("--lr", type=float, default=3e-4, help="head learning rate")
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=6, help="early-stopping epochs")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--limit", type=int, default=0, help="use only N train listings (smoke tests)")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--eval-test", action="store_true", help="score best.pt on the test split")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def metrics_from_confusion(cm):
    """cm[true][pred] -> exact accuracy, within-1 accuracy, MAE (grades), macro-F1."""
    n = cm.sum().item()
    idx = torch.arange(NUM_CLASSES)
    dist = (idx[:, None] - idx[None, :]).abs()
    tp = cm.diag().float()
    prec = tp / cm.sum(0).clamp(min=1)
    rec = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-9)
    present = cm.sum(1) > 0
    return {
        "acc": tp.sum().item() / n,
        "within1": cm[dist <= 1].sum().item() / n,
        "mae": (cm * dist).sum().item() / n,
        "macro_f1": f1[present].mean().item(),
        "n": n,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for corners, cards, y in loader:
        pred = model(corners.to(device), cards.to(device)).argmax(1).cpu()
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    return metrics_from_confusion(cm), cm


def make_loader(rows, processed, train, args, device):
    ds = CardGradeDataset(rows, processed, train=train, augment=not args.no_augment)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train, drop_last=False,
                      num_workers=args.num_workers, pin_memory=device.type == "cuda",
                      persistent_workers=args.num_workers > 0)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data_root = Path(args.data_root)
    processed = data_root / "images" / "processed"
    print(f"torch {torch.__version__} | device: {device}")

    rows = load_splits(data_root, seed=args.seed)
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        split["train"] = split["train"][:args.limit]
        split["val"] = split["val"][:max(16, args.limit // 4)]
        split["test"] = split["test"][:max(16, args.limit // 4)]
    print("listings:", {s: len(v) for s, v in split.items()})

    counts = Counter(r["grade"] - 1 for r in split["train"])
    weights = torch.tensor([1 / math.sqrt(counts[c]) if counts[c] else 0.0
                            for c in range(NUM_CLASSES)])
    weights = weights / weights[weights > 0].mean()
    majority = counts.most_common(1)[0][0]
    val_majority_acc = sum(r["grade"] - 1 == majority for r in split["val"]) / len(split["val"])
    print(f"majority-class baseline (always PSA {majority + 1}): val acc {val_majority_acc:.3f}")

    train_loader = make_loader(split["train"], processed, True, args, device)
    val_loader = make_loader(split["val"], processed, False, args, device)

    model = GradeNet(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.param_groups(args.backbone_lr, args.lr),
                                  weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total, warmup = args.epochs * steps_per_epoch, steps_per_epoch

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    log_f = open(run_dir / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "train_loss", "train_acc", "val_acc", "val_within1", "val_mae",
                  "val_macro_f1", "seconds"])

    best_acc, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = correct = seen = 0
        for corners, cards, y in train_loader:
            corners, cards, y = corners.to(device), cards.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(corners, cards)
                loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        val, val_cm = evaluate(model, val_loader, device)
        secs = time.time() - t0
        log.writerow([epoch, f"{loss_sum / seen:.4f}", f"{correct / seen:.4f}", f"{val['acc']:.4f}",
                      f"{val['within1']:.4f}", f"{val['mae']:.4f}", f"{val['macro_f1']:.4f}", f"{secs:.0f}"])
        log_f.flush()
        print(f"epoch {epoch:2d} | train loss {loss_sum / seen:.3f} acc {correct / seen:.3f} | "
              f"val acc {val['acc']:.3f} within1 {val['within1']:.3f} mae {val['mae']:.2f} "
              f"f1 {val['macro_f1']:.3f} | {secs:.0f}s")

        if val["acc"] > best_acc:
            best_acc, best_epoch = val["acc"], epoch
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch, "val": val, "args": vars(args)}, run_dir / "best.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
    log_f.close()

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    results = {"best_epoch": best_epoch, "val_majority_acc": val_majority_acc}
    results["val"], cm = evaluate(model, val_loader, device)
    results["val_confusion"] = cm.tolist()
    if args.eval_test:
        test_loader = make_loader(split["test"], processed, False, args, device)
        results["test"], cm = evaluate(model, test_loader, device)
        results["test_confusion"] = cm.tolist()
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    print(f"\nbest epoch {best_epoch}: val {results['val']}")
    if args.eval_test:
        print(f"test {results['test']}")
    print("val confusion (rows = true PSA 1..10, cols = predicted):")
    for g, row in enumerate(results["val_confusion"], 1):
        print(f"  {g:2d} " + " ".join(f"{v:4d}" for v in row))
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
