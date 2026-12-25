"""colab exec -s nearmiss -f train/colab_run.py: starts colab_all.sh beside the kernel, logged to /content/run.log, and returns. Safe to send again: it never starts a second one, and a stopped job resumes.
Then send colab_ping.py every 15 minutes: Colab removes a machine whose kernel nobody calls for some 20 minutes."""
import os, subprocess
if subprocess.run(["pgrep", "-f", "job/train/colab_all.sh"], stdout=subprocess.DEVNULL).returncode == 0: print("RUNNING already")
else:
    if not os.path.exists("/content/job/train/colab_all.sh"): subprocess.run("mkdir -p /content/job && tar xzf /content/job.tgz -C /content/job", shell=True, check=True)
    job = subprocess.Popen(["bash", "/content/job/train/colab_all.sh"], stdin=subprocess.DEVNULL, stdout=open("/content/run.log", "w"), stderr=subprocess.STDOUT, cwd="/content", start_new_session=True)
    print("STARTED", job.pid)
