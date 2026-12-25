#!/usr/bin/env python3
"""AP50 by recording, on the training machine.     ap_by.py <data folder> <weights> <out.json>
Scenes 020 and 021 are one recording rendered twice, so they count once: "020+022" is the number we publish, the other groups stand beside it."""
import json, sys
from pathlib import Path
import torch
from train import TwinExp, evaluate
data, weights, out = sys.argv[1:4]; exp = TwinExp(data); model = exp.get_model()
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"]); model.to("cuda")
res = evaluate(model, exp, "cuda", {"020+022": [20, 22], "020": [20], "021, the same recording rendered again": [21], "022": [22], "all three, as in the training log": [20, 21, 22]})
Path(out).write_text(json.dumps(dict(weights=Path(weights).name, groups=res), indent=1) + "\n"); [print(k, json.dumps(v)) for k, v in res.items()]
