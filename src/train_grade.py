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
from grade_model import GradeNet, confidence, decode, grade_probs, ordinal_loss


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
    p.add_argument("--no-class-weights", action="store_true")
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

def ece(conf, correct, bins=10):
    """Expected calibration error: |accuracy - mean confidence| per bin, averaged."""
    total = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(correct[m].float().mean().item() - conf[m].mean().item())
    return total

def nll(logits, y, temperature=1.0):
    p = grade_probs(logits, temperature).gather(1, y[:, None]).clamp(min=1e-8)
    return -p.log().mean()

def fit_temperature(logits, y):
    log_t = torch.zeros((), requires_grad=True)       # optimize log T so T stays > 0
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad()
        loss = nll(logits, y, log_t.exp())
        loss.backward()
        return loss
    opt.step(closure)
    return log_t.exp().item()


@torch.no_grad()
def collect_logits(model, loader, device, use_amp):
    model.eval()
    outs, ys = [], []
    for corners, cards, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(corners.to(device), cards.to(device))
        outs.append(lg.float().cpu())
        ys.append(y)
    return torch.cat(outs), torch.cat(ys)

def score(logits, y, temperature=1.0):
    pred = decode(logits)
    cm = torch.bincount(y * NUM_CLASSES + pred, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)
    m = metrics_from_confusion(cm)
    c = confidence(logits, temperature)
    m["nll"] = nll(logits, y, temperature).item()
    m["ece_exact"] = ece(c["p_exact"], pred == y)
    m["ece_within1"] = ece(c["p_within1"], (pred - y).abs() <= 1)
    return m, cm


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
    if args.no_class_weights:
        weights = torch.ones(NUM_CLASSES)
    weights = weights.to(device)
    majority = counts.most_common(1)[0][0]
    val_majority_acc = sum(r["grade"] - 1 == majority for r in split["val"]) / len(split["val"])
    print(f"majority-class baseline (always PSA {majority + 1}): val acc {val_majority_acc:.3f}")

    train_loader = make_loader(split["train"], processed, True, args, device)
    val_loader = make_loader(split["val"], processed, False, args, device)

    model = GradeNet(pretrained=True).to(device)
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
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    log_f = open(run_dir / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "train_loss", "train_acc", "val_acc", "val_within1", "val_mae",
                  "val_macro_f1", "seconds"])

    best_mae, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = correct = seen = 0
        for corners, cards, y in train_loader:
            corners, cards, y = corners.to(device), cards.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(corners, cards)
                loss = ordinal_loss(logits, y, weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (decode(logits) == y).sum().item()
            seen += len(y)

        val_logits, val_y = collect_logits(model, val_loader, device, use_amp)
        val, val_cm = score(val_logits, val_y)
        secs = time.time() - t0
        log.writerow([epoch, f"{loss_sum / seen:.4f}", f"{correct / seen:.4f}", f"{val['acc']:.4f}",
                      f"{val['within1']:.4f}", f"{val['mae']:.4f}", f"{val['macro_f1']:.4f}", f"{secs:.0f}"])
        log_f.flush()
        print(f"epoch {epoch:2d} | train loss {loss_sum / seen:.3f} acc {correct / seen:.3f} | "
              f"val acc {val['acc']:.3f} within1 {val['within1']:.3f} mae {val['mae']:.2f} "
              f"f1 {val['macro_f1']:.3f} | {secs:.0f}s")

        if val["mae"] < best_mae:
            best_mae, best_epoch = val["mae"], epoch
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch, "val": val, "args": vars(args)}, run_dir / "best.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
    log_f.close()

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["model"])

    val_logits, val_y = collect_logits(model, val_loader, device, use_amp)
    T = fit_temperature(val_logits, val_y)
    results = {"best_epoch": best_epoch, "val_majority_acc": val_majority_acc, "temperature": T}
    results["val_before_T"], _ = score(val_logits, val_y, 1.0)
    results["val_after_T"], cm = score(val_logits, val_y, T)
    results["val_confusion"] = cm.tolist()

    ckpt["temperature"] = T
    torch.save(ckpt, run_dir / "best.pt")

    if args.eval_test:
        test_loader = make_loader(split["test"], processed, False, args, device)
        test_logits, test_y = collect_logits(model, test_loader, device, use_amp)
        results["test_before_T"], _ = score(test_logits, test_y, 1.0)
        results["test_after_T"], cm = score(test_logits, test_y, T)
        results["test_confusion"] = cm.tolist()
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    print(f"\nbest epoch {best_epoch}, T = {T:.2f}")
    print(f"val before T: {results['val_before_T']}")
    print(f"val after  T: {results['val_after_T']}")
    if args.eval_test:
        print(f"test before T: {results['test_before_T']}")
        print(f"test after  T: {results['test_after_T']}")


if __name__ == "__main__":
    main()
