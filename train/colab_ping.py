"""The small call every 15 minutes that keeps the machine: says how far colab_all.sh is."""
import re, subprocess
def text(p):
    try: return open(p, errors="replace").read()
    except OSError: return ""
run, log = text("/content/run.log"), text("/content/runs/s960/train.log"); alive = subprocess.run(["pgrep", "-f", "job/train/colab_all.sh"], stdout=subprocess.DEVNULL).returncode == 0
state = "DONE" if "ALL DONE" in run else "WORKING" if alive else "STOPPED"
print("PING", state, "epoch", max([int(e) for e in re.findall(r"epoch (\d+) val", log)] or [0]), "|", " / ".join(run.replace("\r", "\n").strip().splitlines()[-(2 if alive else 8):])[-900:])
