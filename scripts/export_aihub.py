"""Compile our YOLOX-S to a w8a8 TFLite for the IQ-9075 with Qualcomm AI Hub.

    image      uint8 [1, 544, 960, 3]  RGB, 0-255
    offset     [1, N, 2]  box centre, in strides from its grid cell
    size       [1, N, 2]  log of width and height in strides
    scores     [1, N]     objectness x best class probability
    class_idx  uint8 [1, N]  0 = person, 1 = forklift (with --coco: COCO's 80 classes)
Qualcomm's sample YOLOX decodes its boxes inside the graph. In 8 bits that leaves edges on multiples of 1/255 of the
picture, 7.5 px at 1080p, far too coarse to say where someone stands. Offsets and sizes need little range, so they
keep their precision, and app/yolox_out.py turns them into boxes. The wrapper (Exportable) is adapted from the YOLOX model in Qualcomm AI Hub
Models, Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries, BSD-3-Clause.
YOLOX trains on BGR and the camera path feeds RGB, so the first convolution's input channels
are swapped once here; the check proves the exported graph equals the trained one.

    python scripts/export_aihub.py ema.pth --calib calib --out models/twin_s960 --submit      # its environment: step 3 of the README; YOLOX=<folder> if YOLOX is not in vendor/YOLOX
"""
import argparse, copy, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "app"), os.environ.get("YOLOX", str(ROOT / "vendor/YOLOX"))]
from exp import TwinExp  # noqa: E402
from yolox_out import corners as decode  # noqa: E402
from yolox.models.network_blocks import SiLU  # noqa: E402
from yolox.utils import replace_module  # noqa: E402
H, W = 544, 960


def load_model(path, coco):
    exp = TwinExp(".")
    if coco:
        from yolox.exp import get_exp
        model = get_exp(None, "yolox-s").get_model()
    else: model = exp.get_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"]); return model.eval()


def bgr_to_rgb_first_conv(model):
    """Permute the stem convolution's input channels so the model takes RGB.

    YOLOX's Focus stem stacks four 2x2-subsampled copies of the image along
    channels (12 = 4 x BGR) before its first convolution; reverse each triple."""
    conv = model.backbone.backbone.stem.conv.conv
    w = conv.weight.data
    perm = [g * 3 + (2 - c) for g in range(4) for c in range(3)]
    conv.weight.data = w[:, perm].clone()


class Exportable(nn.Module):
    """YOLOX with its box decoding in the graph (adapted from Qualcomm AI Hub Models, BSD-3-Clause)."""

    def __init__(self, model):
        super().__init__()
        self.model = replace_module(model, nn.SiLU, SiLU)  # plain x*sigmoid(x), as AI Hub's wrapper

    def forward(self, image):
        head = self.model.head
        fpn = self.model.backbone(image * 255.0)
        xy_list, sc_list = [], []
        for k, x in enumerate(fpn):
            x = head.stems[k](x)
            cls_out = head.cls_preds[k](head.cls_convs[k](x))
            reg_feat = head.reg_convs[k](x)
            reg_out = head.reg_preds[k](reg_feat)
            obj_out = head.obj_preds[k](reg_feat)
            xy_list.append(reg_out)
            sc_list.append(torch.cat((obj_out.sigmoid(), cls_out.sigmoid()), 1))
        raw = torch.cat([x.flatten(start_dim=2) for x in xy_list], 2).permute(0, 2, 1)
        scores = torch.cat([x.flatten(start_dim=2) for x in sc_list], 2).permute(0, 2, 1)
        conf, cls = scores.split_with_sizes([1, scores.shape[-1] - 1], dim=-1)
        best, idx = torch.max(cls, -1, keepdim=False)
        return raw[..., :2], raw[..., 2:], best * conf.squeeze(-1), idx.to(torch.uint8)


def picture(path):
    """A 16:9 frame at 960 x 540 with 4 rows of padding below, as in training (114) and from IMSDK (0, close enough)."""
    img = cv2.resize(cv2.imread(str(path)), (960, 540), interpolation=cv2.INTER_AREA)
    return np.concatenate([img, np.full((H - 540, W, 3), 114, np.uint8)])


def check(model, wrapped, files):
    """The RGB graph for the board must give the trained BGR model's boxes and scores."""
    for f in files:
        bgr = picture(f)
        with torch.no_grad():
            ref = model(torch.from_numpy(bgr.transpose(2, 0, 1)).float()[None])[0]
            offset, size, scores, idx = wrapped(torch.from_numpy(bgr[..., ::-1].transpose(2, 0, 1).copy()).float()[None] / 255)
        want = ref[:, 5:].max(-1).values * ref[:, 4]
        corners = torch.cat([ref[:, :2] - ref[:, 2:4] / 2, ref[:, :2] + ref[:, 2:4] / 2], -1)
        boxes = torch.from_numpy(decode(offset[0].numpy(), size[0].numpy(), np.arange(len(offset[0]))))
        d_box, d_score = (boxes - corners).abs().max().item(), (scores[0] - want).abs().max().item()
        same = (idx[0].long() == ref[:, 5:].argmax(-1)).float().mean().item()
        print(f"{f.name}: boxes within {d_box:.4f} px, scores within {d_score:.6f}, classes agree {same:.4f}, over 0.5: {(scores > .5).sum().item()}")
        assert d_box < 0.05 and d_score < 1e-4, "the exported graph differs from the trained one"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt", type=Path); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True, help="folder of frames"); ap.add_argument("--coco", action="store_true")
    ap.add_argument("--submit", action="store_true"); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.calib.glob("*.jpg")); assert len(files) >= 26, "26 frames or more"
    model = load_model(a.ckpt, a.coco); model.head.decode_in_inference = True; plain = copy.deepcopy(model)
    bgr_to_rgb_first_conv(model); wrapped = Exportable(model).eval(); check(plain, wrapped, files[:: max(1, len(files) // 4)][:4])
    traced = torch.jit.trace(wrapped, torch.rand(1, 3, H, W), check_trace=False)
    if not a.submit: return
    import qai_hub as hub
    dev, spec, names = hub.Device(attributes="chipset:qualcomm-qcs9075"), {"image": ((1, 3, H, W), "float32")}, "offset,size,scores,class_idx"
    j1 = hub.submit_compile_job(model=traced, input_specs=spec, device=dev, name=f"{a.out.name}-onnx", options=f"--target_runtime onnx --output_names {names}")
    print("onnx compile", j1.job_id, flush=True)
    calib = [(picture(f)[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None] for f in files]
    j2 = hub.submit_quantize_job(model=j1.get_target_model(), calibration_data={"image": calib}, weights_dtype=hub.QuantizeDtype.INT8,
                                 activations_dtype=hub.QuantizeDtype.INT8, name=f"{a.out.name}-w8a8")
    print("quantize", j2.job_id, flush=True)
    opts = f"--target_runtime tflite --output_names {names} --force_channel_last_input image --quantize_io --quantize_io_type uint8"
    j3 = hub.submit_compile_job(model=j2.get_target_model(), device=dev, name=f"{a.out.name}-tflite", options=opts)
    print("tflite compile", j3.job_id, flush=True); j3.get_target_model().download(str(a.out / "model.tflite"))
    (a.out / "aihub_jobs.json").write_text(json.dumps(dict(checkpoint=str(a.ckpt), onnx=j1.job_id, quantize=j2.job_id, tflite=j3.job_id, options=opts,
                                                           calibration=[f.name for f in files]), indent=1)); print("saved", a.out / "model.tflite")


if __name__ == "__main__":
    main()
