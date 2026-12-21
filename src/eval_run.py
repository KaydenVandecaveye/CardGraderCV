import argparse, json
from pathlib import Path
import torch
from grade_data import load_splits
from grade_model import GradeNet
from train_grade import collect_logits, fit_temperature, make_loader, pick_device, score

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--data-root", default="data")
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--num-workers", type=int, default=0)
p.add_argument("--device", default="auto")
p.add_argument("--eval-test", action="store_true")
args = p.parse_args()
args.no_augment = True                      # make_loader reads this; eval never augments

device = pick_device(args.device)
use_amp = device.type == "cuda"
processed = Path(args.data_root) / "images" / "processed"
rows = load_splits(args.data_root)
split = {s: [r for r in rows if r["split"] == s] for s in ("val", "test")}

ckpt = torch.load(Path(args.run_dir) / "best.pt", map_location="cpu")
model = GradeNet(pretrained=False).to(device)
model.load_state_dict(ckpt["model"])

val_loader = make_loader(split["val"], processed, False, args, device)
val_logits, val_y = collect_logits(model, val_loader, device, use_amp)
T = fit_temperature(val_logits, val_y)
results = {"best_epoch": ckpt["epoch"], "temperature": T}
results["val_before_T"], _ = score(val_logits, val_y, 1.0)
results["val_after_T"], cm = score(val_logits, val_y, T)
results["val_confusion"] = cm.tolist()

if args.eval_test:
    test_loader = make_loader(split["test"], processed, False, args, device)
    test_logits, test_y = collect_logits(model, test_loader, device, use_amp)
    results["test_before_T"], _ = score(test_logits, test_y, 1.0)
    results["test_after_T"], cm = score(test_logits, test_y, T)
    results["test_confusion"] = cm.tolist()

ckpt["temperature"] = T
torch.save(ckpt, Path(args.run_dir) / "best.pt")
(Path(args.run_dir) / "metrics.json").write_text(json.dumps(results, indent=2))
print(json.dumps({k: v for k, v in results.items() if "confusion" not in k}, indent=2))