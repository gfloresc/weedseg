"""Entrenamiento con presupuesto fijo de iteraciones, checkpoint periódico y reanudación automática.

Uso: python -m weedseg.train --config configs/m1_segformer_t3.yaml [--seed 0] [--opts train.iters=100 ...]
Sin --seed se corren todas las semillas de `train.seeds` en secuencia (cada una reanuda si ya empezó).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

from weedseg.datasets import build_dataset
from weedseg.evaluate import evaluate
from weedseg.models import build_model
from weedseg.utils.config import load_config
from weedseg.utils.losses import CEDiceLoss, SkeletonRecallLoss
from weedseg.utils.summary import write_summary


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(warmup: int, total: int):
    def f(it):
        if it < warmup:
            return (it + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (it - warmup) / max(1, total - warmup)))
    return f


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def infinite(loader):
    while True:
        yield from loader


def log(path: Path, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def train_one(cfg: dict, seed: int):
    t, d = cfg["train"], cfg["data"]
    run_id = f"{cfg['run_name']}_s{seed}"
    out = Path(cfg["out_root"]) / "results" / run_id
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logf = out / "train.log"
    if (out / "metrics.json").exists():
        log(logf, f"{run_id}: ya terminado, se omite")
        return
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    seed_all(seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_ds = build_dataset(cfg, "train", train=True, seed=seed)
    # val_split: none = sin selección por validación (régimen de pocas etiquetas del dominio destino): se evalúa el
    # último checkpoint.
    val_split = d.get("val_split", "val")
    val_ds = None if val_split == "none" else build_dataset(cfg, val_split, train=False)
    nc = len(train_ds.classes)
    model = build_model(cfg, nc).to(device)
    init = cfg["model"].get("init_ckpt")
    if init:  # p. ej. el best.pt de CropAndWeed con la misma semilla, para ajustar en el dominio destino
        init = Path(init.format(seed=seed, out_root=cfg["out_root"]))
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["model"])
        log(logf, f"pesos iniciales de {init}")
    enc, head = model.param_groups()
    # Regla común: pesos preentrenados con lr base; parámetros nuevos (decoder, LoRA) con lr * head_lr_mult.
    groups = [{"params": [p for p in enc if p.requires_grad], "lr": t["lr"]},
              {"params": [p for p in head if p.requires_grad], "lr": t["lr"] * t.get("head_lr_mult", 10)}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=t["weight_decay"])
    log(logf, f"parámetros entrenables: {sum(p.numel() for g in groups for p in g['params']) / 1e6:.2f} M")
    total = t["iters"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(t["warmup_iters"], total))
    crit = CEDiceLoss(nc, ce_weight=cfg["loss"]["ce_weight"], dice_weight=cfg["loss"]["dice_weight"],
                      dice_present_only=cfg["loss"].get("dice_present_only", False))
    skel_w = cfg["loss"].get("skel_weight", 0.0)
    skel = SkeletonRecallLoss(list(range(1, nc))) if skel_w > 0 else None  # todas las clases de planta
    amp = torch.bfloat16 if t.get("amp", "bf16") == "bf16" else None

    it, best, elapsed, train_peak = 0, -1.0, 0.0, 0.0
    last = ckpt_dir / "last.pt"
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        it, best, elapsed = s["iter"], s["best"], s["elapsed"]
        train_peak = s.get("train_peak", 0.0)
        torch.set_rng_state(s["rng_cpu"])
        torch.cuda.set_rng_state(s["rng_cuda"])
        log(logf, f"{run_id}: reanudando desde iteración {it}")
    else:
        log(logf, f"{run_id}: inicio. train={len(train_ds)} val={len(val_ds) if val_ds else 0} "
                  f"clases={train_ds.classes}")

    # El muestreador se re-siembra con (seed, it) para que la reanudación sea determinista.
    g = torch.Generator().manual_seed(seed * 1_000_003 + it)
    sampler = RandomSampler(train_ds, replacement=True, num_samples=10 ** 9, generator=g)
    loader = DataLoader(train_ds, batch_size=t["batch_size"], sampler=sampler, num_workers=t["num_workers"],
                        pin_memory=True, drop_last=True, persistent_workers=True,
                        worker_init_fn=lambda w: np.random.seed((seed * 7919 + it * 31 + w) % 2 ** 32))
    batches = infinite(loader)

    def checkpoint(path):
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "iter": it, "best": best, "elapsed": elapsed + (time.time() - t_start), "train_peak": train_peak,
                     "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, path)

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    acc = t.get("grad_accum", 1)
    run_loss = 0.0
    while it < total:
        opt.zero_grad(set_to_none=True)
        for _ in range(acc):
            b = next(batches)
            x = b["image"].to(device, non_blocking=True)
            y = b["mask"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                logits = model(x)
            loss, parts = crit(logits.float(), y)
            if skel is not None:  # peso con calentamiento lineal durante 2x warmup
                loss = loss + skel_w * min(1.0, it / (2 * t["warmup_iters"])) * skel(logits, y)
            (loss / acc).backward()
            run_loss += loss.item() / acc
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], t.get("grad_clip", 1.0))
        opt.step()
        sched.step()
        it += 1

        if it % t["log_every"] == 0:
            el = elapsed + time.time() - t_start
            log(logf, f"it {it}/{total} loss {run_loss / t['log_every']:.4f} ce {parts['ce']:.4f} "
                      f"dice {parts['dice']:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"mem {torch.cuda.max_memory_allocated(device) / 2 ** 20:.0f}MB t {el / 60:.1f}min")
            run_loss = 0.0
        if val_ds is None and it == total:
            checkpoint(ckpt_dir / "best.pt")
        elif val_ds is not None and (it % t["val_every"] == 0 or it == total):
            # evaluate() reinicia el contador de memoria pico: se guarda antes el pico de entrenamiento.
            train_peak = max(train_peak, torch.cuda.max_memory_allocated(device) / 2 ** 20)
            r = evaluate(model, val_ds, cfg, device)
            torch.cuda.reset_peak_memory_stats(device)
            log(logf, f"val it {it}: mIoU {r['miou']:.4f} DSC {r['dsc_macro']:.4f} " +
                " ".join(f"{c}={v['iou']:.3f}" for c, v in r["per_class"].items()))
            if r["miou"] > best:
                best = r["miou"]
                checkpoint(ckpt_dir / "best.pt")
        if it % t["ckpt_every"] == 0 or it == total:
            checkpoint(last)
        if t.get("stop_after") and it >= t["stop_after"]:  # solo para probar la reanudación
            log(logf, f"stop_after={t['stop_after']}: interrupción simulada")
            return

    train_time = elapsed + time.time() - t_start
    train_peak = max(train_peak, torch.cuda.max_memory_allocated(device) / 2 ** 20)
    # Se libera el optimizador para que la memoria de inferencia medida sea solo la del modelo.
    del loader, batches, opt, sched
    torch.cuda.empty_cache()

    # Evaluación final con el mejor checkpoint según val.
    s = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(s["model"])
    val_res = evaluate(model, val_ds, cfg, device) if val_ds is not None else None
    test_res = evaluate(model, build_dataset(cfg, d.get("test_split", "test"), train=False), cfg, device,
                        objects=True)
    metrics = {"run_id": run_id, "run_name": cfg["run_name"], "model": cfg["model"]["name"],
               "treatment": d["treatment"], "split": d["split_dir"], "seed": seed, "iters": total,
               "best_iter": s["iter"], "train_time_s": train_time, "train_peak_gpu_mem_mb": train_peak,
               "val": val_res, "test": test_res}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not t.get("keep_last", False):
        last.unlink(missing_ok=True)
    log(logf, f"{run_id}: fin. tiempo {train_time / 60:.1f} min; test mIoU {test_res['miou']:.4f}")
    write_summary(out.parent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--opts", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    seeds = [args.seed] if args.seed is not None else cfg["train"]["seeds"]
    for s in seeds:
        train_one(cfg, s)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Sin esto, los workers persistentes del DataLoader pueden dejar el proceso colgado tras un error.
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
