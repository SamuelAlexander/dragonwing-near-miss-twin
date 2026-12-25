#!/usr/bin/env python3
"""The cameras of a staged clip as one calibration.json, for TWIN_CALIB and app/live.py.     truth_to_calib.py <out.json> <truth.json of camera 0> <1> <2> <3>
truth.json holds Blender's camera: "matrix" (camera to world, looking along -z, y up) and "lens" in mm on a 36 mm sensor."""
import json, sys
from pathlib import Path
import numpy as np
out, *views = sys.argv[1:]; sensors = []
for i, v in enumerate(views):
    c = json.loads(Path(v).expanduser().read_text())["camera"]; M = np.array(c["matrix"], float); R = (M[:3, :3] * [1, -1, -1]).T; f = c["lens"] / 36 * 1920
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-4), "the matrix is not a plain rotation"
    sensors.append(dict(type="camera", id=f"Camera_{i:04d}", attributes=[dict(name="fps", value="24"), dict(name="frameWidth", value="1920"), dict(name="frameHeight", value="1080")],
                        intrinsicMatrix=[[f, 0, 960], [0, f, 540], [0, 0, 1]], extrinsicMatrix=np.c_[R, -R @ M[:3, 3]].tolist()))
Path(out).write_text(json.dumps(dict(calibrationType="cartesian", sensors=sensors), indent=1) + "\n"); print(out, len(sensors), "cameras")
