"""StereoViT training. Step-based; resumes from <output_dir>/checkpoint-last.pth.

    torchrun --nnodes 16 --nproc_per_node 4 ... scripts/train.py --config configs/stereovit_l.yaml --output_dir runs/L
    python scripts/train.py --config ... --output_dir ... optim.batch_size=1 data.root=/path/to/datasets   # overrides

The effective batch is batch_size x GPUs x accum_iter (128 for the released models); keep it when changing the GPU count.
"""
import argparse
import contextlib
import datetime
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader

from stereovit.data.eval_sets import THRESH, build
from stereovit.data.train_sets import build_mixture
from stereovit.inference import infer
from stereovit.loss import MixLaplacianLoss
from stereovit.metrics import DispMetrics
from stereovit.model.pretrained import build_from_pretrained_parts
from stereovit.model.stereovit import StereoViT


def load_config(path, overrides):
    cfg = yaml.safe_load(open(path))
    for kv in overrides:
        k, v = kv.split("=", 1)
        d = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            d = d[p]
        d[leaf] = yaml.safe_load(v)
    return cfg


def setup_ddp():
    if "RANK" not in os.environ:
        return 0, 1, 0
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    return dist.get_rank(), dist.get_world_size(), local


def lr_at(step, o):
    """Linear warm-up, then linear decay to 0 at total_steps."""
    if step < o["warmup_steps"]:
        return o["lr"] * step / max(1, o["warmup_steps"])
    t = min(1.0, (step - o["warmup_steps"]) / max(1, o["total_steps"] - o["warmup_steps"]))
    return o["lr"] * (1.0 - t)


class Sampler(torch.utils.data.Sampler):
    """Random order per epoch, split over ranks; resumable inside an epoch (start_batch)."""

    def __init__(self, n, batch_size, world, rank, seed):
        self.n, self.bs, self.world, self.rank, self.seed = n, batch_size, world, rank, seed
        self.epoch, self.start_batch = 0, 0
        self.num_batches = n // world // batch_size

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        order = np.random.RandomState(self.seed + self.epoch).permutation(self.n)[self.rank::self.world]
        start, self.start_batch = self.start_batch, 0
        for b in range(start, self.num_batches):
            yield order[b * self.bs:(b + 1) * self.bs].tolist()


@torch.no_grad()
def validate(model, val_sets, rank, world):
    model.eval()
    res = {}
    for name, ds in val_sets:
        met = DispMetrics(thresholds=(THRESH[name],))
        for i in range(rank, len(ds), world):
            s = ds[i]
            with torch.autocast("cuda", dtype=torch.bfloat16):   # close to, not identical with, pure-bf16 evaluate.py
                d = infer(model, s["img1"], s["img2"])
            met.update(d[None].cpu(), torch.from_numpy(s["disp"])[None], torch.from_numpy(s["valid"])[None])
        res[name] = met.compute(distributed=dist.is_initialized())
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value, e.g. optim.lr=2e-5")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    o, dc, lg = cfg["optim"], cfg["data"], cfg["log"]
    o["warmup_steps"] = o.get("warmup_steps") or int(round(o["warmup_frac"] * o["total_steps"]))

    torch.backends.cuda.enable_cudnn_sdp(False)   # cuDNN attention backward gave NaN on some window shapes
    rank, world, local = setup_ddp()
    device = torch.device("cuda", local)
    torch.manual_seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)
    os.makedirs(a.output_dir, exist_ok=True)

    # model: from the pretrained parts or from StereoViT weights (fine-tuning)
    if cfg.get("init_weights"):
        model = StereoViT(**cfg["model"])
        from safetensors.torch import load_file
        from stereovit.inference import _files   # a released model name (e.g. stereovit-l) or a weights folder
        model.load_state_dict(load_file(_files(cfg["init_weights"])[1]), strict=True)
    else:
        model = build_from_pretrained_parts(**cfg["model"])
    model.encoder.vit.mask_token.requires_grad_(False)   # pretraining-only parameter (unused; would break DDP)
    model.encoder.vit.grad_ckpt = model.decoder.grad_ckpt = cfg.get("grad_ckpt", False)
    model = model.to(device).train()
    raw = model
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])

    # optimiser: the ViT at lr x encoder_lr_mult; the new input projection gets its own gradient-clipping group
    groups = {}
    for n, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        part = "new" if n.startswith(tuple(o["new_params"])) else "enc" if n.startswith("encoder.") else "dec"
        wd = 0.0 if (p.ndim == 1 or n.endswith(".bias")) else o["weight_decay"]
        groups.setdefault((part, wd), []).append(p)
    mult = {"enc": o["encoder_lr_mult"], "dec": 1.0, "new": 1.0}
    opt = torch.optim.AdamW([{"params": ps, "weight_decay": wd, "lr_mult": mult[part]} for (part, wd), ps in groups.items()],
                            lr=o["lr"], betas=(0.9, 0.95))
    clip_sets = [[p for (part, _), ps in groups.items() if part != "new" for p in ps],
                 [p for (part, _), ps in groups.items() if part == "new" for p in ps]]

    step, last = 0, os.path.join(a.output_dir, "checkpoint-last.pth")
    if os.path.isfile(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); step = ck["step"]
        if rank == 0:
            print(f"[resume] step {step}", flush=True)

    train_ds = build_mixture(dc)
    val_sets = [(n, build(n, dc["root"])) for n in lg.get("val_sets", [])]
    if rank == 0:
        print(f"[data] {len(train_ds):,} training pairs\n{train_ds.summary()}", flush=True)
    sampler = Sampler(len(train_ds), o["batch_size"], world, rank, cfg["seed"])
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=dc["num_workers"], pin_memory=True,
                        persistent_workers=dc["num_workers"] > 0)
    accum = o.get("accum_iter", 1)
    epoch, sampler.start_batch = divmod(step * accum, len(sampler))
    torch.manual_seed(cfg["seed"] + rank + 1_000_003 * step)
    np.random.seed((cfg["seed"] + rank + 1_000_003 * step) % 2 ** 32)
    crit = MixLaplacianLoss()

    t0, seen, micro, skipped, bad_any = time.time(), 0, 0, 0, 0.0
    while step < o["total_steps"]:
        sampler.epoch = epoch
        for images, disp, valid in loader:
            if step >= o["total_steps"]:
                break
            lr = lr_at(step, o)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            images, disp, valid = (x.to(device, non_blocking=True) for x in (images, disp, valid))
            sync = micro == accum - 1
            with model.no_sync() if world > 1 and not sync else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(images[:, 0], images[:, 1])
                    loss = crit(out["disp"][:, None], disp[:, None], valid, out["mol"][:, None])
                bad = (~torch.isfinite(loss.detach())).float()   # a non-finite loss skips the step on every rank
                if world > 1:
                    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                if not bad.item():
                    (loss / accum).backward()
            bad_any = max(bad_any, bad.item())
            seen += images.shape[0] * world
            micro += 1
            if not sync:
                continue
            micro = 0
            gnorm = max(float(torch.nn.utils.clip_grad_norm_(ps, o["clip_grad"])) for ps in clip_sets if ps)
            if math.isfinite(gnorm) and not bad_any:
                opt.step()
            else:
                skipped += 1
            bad_any = 0.0
            opt.zero_grad(set_to_none=True)
            step += 1

            if rank == 0 and step % lg["log_every"] == 0:
                m = DispMetrics(thresholds=(1.0, 3.0))
                m.update(out["disp"][:, 0].detach(), disp[:, 0], valid[:, 0])
                r = m.compute()
                print(f"step {step:>7d}/{o['total_steps']}  loss {loss.item():.4f}  epe {r.get('epe', float('nan')):.3f}  "
                      f"|g| {gnorm:.3f}  lr {lr:.2e}  skipped {skipped}  {seen / (time.time() - t0):.1f} img/s", flush=True)
            if rank == 0 and step % lg["ckpt_every"] == 0:
                torch.save({"model": raw.state_dict(), "optimizer": opt.state_dict(), "step": step, "config": cfg}, last + ".tmp")
                os.replace(last + ".tmp", last)
            if val_sets and step % lg["val_every"] == 0:
                for name, r in validate(raw, val_sets, rank, world).items():
                    if rank == 0:
                        print(f"[val] step {step} {name}  EPE {r['epe']:.3f}  BP-{THRESH[name]:g} {r[f'bad{THRESH[name]}']:.2f}  D1 {r['d1']:.2f}", flush=True)
        epoch += 1

    if rank == 0:   # released format: model.safetensors + config.json (load with stereovit.load(<output_dir>/final))
        from safetensors.torch import save_file
        d = os.path.join(a.output_dir, "final")
        os.makedirs(d, exist_ok=True)
        save_file({k: v.float().contiguous() for k, v in raw.state_dict().items()}, os.path.join(d, "model.safetensors"))
        json.dump(raw.config, open(os.path.join(d, "config.json"), "w"), indent=1)
        print(f"[done] {step} steps; weights in {d}", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
