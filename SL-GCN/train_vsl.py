"""Training entry point for VSL BiLSTM and plain ST-GCN experiments."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from feeders.vsl_feeder import VSLFeeder
from model.bilstm_vsl import Model as BiLSTM
from model.stgcn_vsl import Model as STGCN


def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def metrics(logits, labels):
    order = np.argsort(logits, axis=1)
    return {
        "top1": float(np.mean(order[:, -1] == labels)),
        "top5": float(np.mean([y in row[-5:] for y, row in zip(labels, order)])),
        "macro_f1": float(f1_score(labels, order[:, -1], average="macro", zero_division=0)),
    }


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              amp=True, max_batches=None):
    training = optimizer is not None; model.train(training)
    losses, logits_all, labels_all = [], [], []
    start = time.perf_counter()
    for step, (data, label, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches: break
        data, label = data.to(device), label.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            output = model(data); loss = criterion(output, label)
        if not torch.isfinite(loss): raise FloatingPointError("NaN/Inf loss")
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        losses.append(loss.item()); logits_all.append(output.detach().float().cpu().numpy()); labels_all.append(label.cpu().numpy())
    if not logits_all:
        raise RuntimeError("No batches were processed")
    result = metrics(np.concatenate(logits_all), np.concatenate(labels_all))
    result.update(loss=float(np.mean(losses)), epoch_time=time.perf_counter() - start)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vsl/vsl_experiments.yaml")
    parser.add_argument("--preset", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))
    run_cfg = {**config, **config["presets"][args.preset]}; run_cfg.pop("presets", None)
    seed_everything(run_cfg["seed"], run_cfg["deterministic"])
    try:
        import wandb
        wandb.init(project=run_cfg["project"], entity=run_cfg.get("entity"), name=args.preset, config=run_cfg, mode=args.wandb_mode)
    except ImportError:
        wandb = None
    layout, model_type = run_cfg["node_layout"], run_cfg["model"]
    node_count = 76 if layout == "full_76" else 62
    common = dict(data_root=run_cfg["data_root"], split="train", node_layout=layout,
                  stream=run_cfg["stream"], model_type=model_type, target_frames=run_cfg["target_frames"],
                  val_fraction=run_cfg["val_fraction"], seed=run_cfg["seed"], online_augmentation=False)
    train_set = VSLFeeder(subset="train", **common); val_set = VSLFeeder(subset="val", **common)
    loader_args = dict(batch_size=run_cfg["batch_size"], num_workers=run_cfg["num_workers"], pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_set, shuffle=True, **loader_args); val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    model = (BiLSTM(num_class=472, num_point=node_count) if model_type == "bilstm" else
             STGCN(num_class=472, num_point=node_count, graph_args={"layout": layout}))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=run_cfg["optimizer"]["lr"], weight_decay=run_cfg["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", **run_cfg["scheduler"])
    criterion = nn.CrossEntropyLoss(); best, stale, start_epoch = -1.0, 0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=run_cfg["amp"] and device.type == "cuda")
    out = Path(run_cfg["output_dir"]) / args.preset; out.mkdir(parents=True, exist_ok=True)
    train_set.graph.export_topology(out); train_set.save_class_mapping(out / "class_to_idx.json")
    if args.resume:
        resume = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume["model"]); optimizer.load_state_dict(resume["optimizer"])
        start_epoch = int(resume["epoch"]) + 1; best = float(resume.get("best", -1.0))
    for epoch in range(start_epoch, run_cfg["epochs"]):
        train_m = run_epoch(model, train_loader, criterion, device, optimizer, scaler, run_cfg["amp"], run_cfg.get("max_batches"))
        val_m = run_epoch(model, val_loader, criterion, device, None, None, run_cfg["amp"], run_cfg.get("max_batches"))
        scheduler.step(val_m[run_cfg["monitor"]]); row = {f"train/{k}": v for k,v in train_m.items()} | {f"val/{k}": v for k,v in val_m.items()} | {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        print(json.dumps(row)); wandb and wandb.log(row)
        score = val_m[run_cfg["monitor"]]
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "config": run_cfg, "epoch": epoch, "metrics": val_m, "best": max(best, score)}
        torch.save(state, out / "last.pt")
        if score > best:
            best, stale = score, 0; torch.save(state, out / "best.pt")
        else: stale += 1
        if stale >= run_cfg["patience"]: break
    if wandb:
        artifact = wandb.Artifact(f"{args.preset}-checkpoint", type="model")
        artifact.add_file(str(out / "best.pt")); wandb.log_artifact(artifact); wandb.finish()

if __name__ == "__main__": main()
