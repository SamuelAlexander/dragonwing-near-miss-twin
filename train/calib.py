"""On the training machine: calib.tgz with 200 random training pictures, for scripts/export_aihub.py --calib.   python job/train/calib.py data
Only from annotations/train.json: the folder data/images also holds the pictures the detector is judged on."""
import json, random, sys, tarfile
from pathlib import Path
data = Path(sys.argv[1]); names = sorted({i["file_name"] for i in json.loads((data / "annotations/train.json").read_text())["images"]}); random.seed(1)
with tarfile.open("calib.tgz", "w:gz") as t: [t.add(data / "images" / n, f"calib/{n}") for n in random.sample(names, 200)]
print("calib.tgz: 200 of", len(names), "training pictures")
