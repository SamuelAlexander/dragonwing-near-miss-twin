#!/usr/bin/env python3
"""Fine-tune YOLOX-S from its COCO weights on one CUDA GPU with mixed precision.
Our own loop around YOLOX.   train.py --data D --out runs/s960 [--resume]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/content/YOLOX"); sys.path.insert(0, str(Path(__file__).parent))
from exp import TwinExp
from yolox.utils import ModelEMA, postprocess


@torch.no_grad()
def evaluate(model, exp, device, groups=None):
    """AP over the validation pictures; with groups {name: [scene numbers]} the same for each group of scenes."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ds = exp.get_eval_dataset(); gt = COCO(str(Path(exp.data_dir) / "annotations/val.json"))
    loader = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=8)
    model.eval(); model.head.decode_in_inference = True; dets = []
    for imgs, _, info, ids in loader:
        with torch.autocast("cuda"):
            out = model(imgs.to(device).float())
        for o, h, w, i in zip(postprocess(out.float(), 2, exp.test_conf, exp.nmsthre), *info, ids):
            if o is None: continue
            o = o.cpu().numpy(); r = min(exp.test_size[0] / float(h), exp.test_size[1] / float(w)); b = o[:, :4] / r
            b[:, 2:] -= b[:, :2]
            dets += [dict(image_id=int(i), category_id=int(c) + 1, bbox=x.tolist(), score=float(s))
                     for x, s, c in zip(b, o[:, 4] * o[:, 5], o[:, 6])]
    found, out = gt.loadRes(dets), {}
    for group, scenes in (groups or {"all": None}).items():
        res = out[group] = {}
        for k, name in ((1, "person"), (2, "forklift")):
            e = COCOeval(gt, found, "bbox"); e.params.catIds = [k]
            if scenes: e.params.imgIds = [i for i, m in gt.imgs.items() if int(m["file_name"].split("_")[1]) in scenes]; res["pictures"] = len(e.params.imgIds)
            e.evaluate(); e.accumulate(); p = e.eval["precision"]; rc = e.eval["recall"]
            v = p[0, :, 0, 0, 2]; a = p[:, :, 0, 0, 2]
            res[name] = dict(AP50=round(float(v[v > -1].mean()), 4), AP=round(float(a[a > -1].mean()), 4), recall50=round(float(rc[0, 0, 0, 2]), 4))
    return out if groups else out["all"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", default="/content/yolox_s.pth"); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--no-aug", type=int, default=3, help="last epochs without mosaic")
    ap.add_argument("--batch", type=int, default=48); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-iters", type=int, default=0); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); log = (a.out / "train.log").open("a")
    def say(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(0); torch.backends.cudnn.benchmark = True; dev = "cuda"
    exp = TwinExp(a.data, a.epochs, a.no_aug, workers=a.workers); model = exp.get_model()
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)["model"]; own = model.state_dict()
    keep = {k: v for k, v in ck.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False); exp.model = model.to(dev).train()
    say(f"{torch.cuda.get_device_name()}, COCO weights {len(keep)}/{len(own)} tensors")
    loader = exp.get_data_loader(batch_size=a.batch, is_distributed=False, no_aug=False); n = len(loader)
    opt = exp.get_optimizer(a.batch); sched = exp.get_lr_scheduler(exp.basic_lr_per_img * a.batch, n)
    ema = ModelEMA(model, 0.9998); scaler = torch.amp.GradScaler("cuda"); start = 0
    if a.resume and (a.out / "last.pth").exists():
        c = torch.load(a.out / "last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(c["train_model"]); ema.ema.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        start = c["epoch"] + 1; ema.updates = start * n; say(f"resumed at epoch {start + 1}")
    say(f"{len(loader.dataset)} images, {n} iterations an epoch"); it = start * n; feed = iter(loader)
    for ep in range(start, a.epochs):
        if ep >= a.epochs - exp.no_aug_epochs and not model.head.use_l1:
            loader.close_mosaic(); model.head.use_l1 = True; say("mosaic off, L1 loss on")
        t0 = time.time()
        for i in range(n):
            x, y, _, _ = next(feed); x, y = x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True).float()
            with torch.autocast("cuda"):
                out = model(x, y)
            opt.zero_grad(); scaler.scale(out["total_loss"]).backward(); scaler.step(opt); scaler.update(); ema.update(model); it += 1
            for g in opt.param_groups: g["lr"] = sched.update_lr(it)
            if (i + 1) % 100 == 0:
                rate = (i + 1) * a.batch / (time.time() - t0)
                say(f"ep {ep + 1}/{a.epochs} it {i + 1}/{n} loss {out['total_loss'].item():.2f} {rate:.0f} img/s, epoch ends in {(n - i - 1) * a.batch / rate / 60:.1f} min")
            if a.max_iters and it >= a.max_iters:
                say(f"timing stop, {(i + 1) * a.batch / (time.time() - t0):.0f} img/s"); return
        res = evaluate(ema.ema, exp, dev); say(f"epoch {ep + 1} val {json.dumps(res)}")
        for name, state in (("last", dict(train_model=model.state_dict(), opt=opt.state_dict())), ("ema", dict(size=exp.input_size))):   # written whole, then renamed: a copy taken meanwhile is never half a file
            torch.save(dict(model=ema.ema.state_dict(), epoch=ep, val=res, **state), a.out / "new.pth"); (a.out / "new.pth").replace(a.out / f"{name}.pth")


if __name__ == "__main__":
    main()
