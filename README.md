# See the collision before the driver does: a live 3D floor from four warehouse cameras

Four ordinary CCTV views become a 3D floor that turns red 2.5 s before a forklift and a worker meet at a staged blind corner.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Qualcomm IMSDK 2.1 (Docker), Python, OpenGL  
**Model:** YOLOX-S fine-tuned on forklifts and people, w8a8, on both NPU cores  
**Difficulty:** Intermediate  
**Time:** An evening with the finished model, 2 hours more to train your own  
**No board yet?** Steps 5 and 6 run on any computer, from simulated boxes  
**Repository:** https://github.com/SamuelAlexander/dragonwing-near-miss-twin

![Cameras 1 and 2 see a forklift, cameras 3 and 4 see a worker behind the rack. On the 3D floor below them the crossing turns red while the rack still hides them from each other](images/hero.gif)

*The tracks, the prediction and the warning are the app's own. The scene isn't real: I staged this corner in 3D and simulated the boxes.*

Here is the app on boxes from the real detector, which runs on the board too:

![A forklift crosses between the racks with three people around it. On the 3D floor the crossing is red and the chip reads Near miss](images/scenario-busy.gif)

*A busy crossing, with the board's own detections. Red boxes are the pairs about to meet. Two more cameras feed the same floor. The scene is rendered, and the detector never trained on it.*

**This is a demo that warns. It is not a safety device.**

## The problem

A forklift comes down an aisle. A worker walks along the next one. A six-meter rack stands between them, so neither knows about the other until the last second or so.

The cameras know. In the staged clip, two of them have the truck and the other two have the worker, but no single camera has both until the last two seconds. Someone would have to watch all four screens, picture the floor plan and work out who will be where in three seconds.

That sum is what this project does. It puts everybody from every camera on the same floor plan, carries each of them a few seconds ahead, and warns when two paths meet. Then it checks the racks to say whether the driver could have seen it coming.

![The same moment from the driver's seat: only racks. The clip freezes, the worker lights up behind the rack, and the view lifts off to show both](images/replay.gif)

*"Can you see him?" Drawn from the app's log, and the replay can take any viewpoint you like. It's the same staged corner: my 3D drawing, with simulated boxes.*

## How it works

![Four cameras are decoded and resized, YOLOX runs on both NPU cores, the app turns boxes into floor points, tracks, predictions and lines of sight, then draws the 3D floor and sends the warning over MQTT](images/how-it-works.png)

*The pictures in it are the app's screen on my staged corner, drawn in 3D with simulated boxes.* On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).

### From a box to a spot on the floor

![A worker with a box around them, seen by camera 3. The bottom of the box is a point on the floor. Cameras 1 and 3 each give an ellipse, and together they make a small one](images/floor.gif)

*The boxes are the board's. "Sure to 0.1 m" is the app's own estimate. Measured on this scene, the median error for people is 0.25 m. The scene is rendered.*

A calibrated camera can turn a pixel into a spot on the floor, as long as the pixel really is on the floor. The bottom of a box usually is: that's where the feet are.

**Gotcha:** hide 0.2 m of someone's feet behind a rack beam, and a camera 3 m up puts them 2 m too far away at 28 m. So every box gives two readings, feet seen and feet hidden, each weighed by how tall the person would then have to be. The track picks the one that fits where the person was a moment ago.

Each reading carries its own uncertainty, a long thin ellipse pointing away from the camera. Two cameras at different angles cross their ellipses, and the overlap is small.

### Two paths, three seconds ahead

![Both paths grow into the next three seconds, wider the farther they reach. A dashed line shows the closest gap and counts it down, and turns red when the warning starts](images/meet.gif)

*The board's boxes and the app's own prediction, on the same rendered scene.*

Every track runs 3 seconds ahead with an uncertainty that widens on the way. For each pair the app finds the closest gap, when it happens, and the chance that it is under 1.5 m from the truck's outline. At 70% or more for 0.2 s, it warns.

Three seconds is not a random choice. A truck at 6 km/h needs about 2.2 s to stop, driver's reaction included (worked out from [Linde's stopping distances](https://lindemh.com.au/about-us/knowledge-and-information-hub/technical-articles/what-is-the-speed-limit-for-forklifts-safe-speed-and-braking-guidelines-in-the-warehouse)). A later warning would come too late.

### Could the driver see it?

![A line from the driver's eye to the worker, cut by a rack and drawn red, then clear as the truck reaches the corner](images/sight.gif)

*The line is the app's own check against the rack map. The scene is my staged corner again, drawn in 3D with simulated boxes.*

The rack map is a list of boxes with heights. A straight line from the driver's eye to the worker's chest either hits a rack or it doesn't. When it does, the warning adds "Neither can see the other". It describes the corner. It never says who was at fault.

## Scenarios

![People walk between the racks, each with a fading path ahead of them, and the floor stays gray](images/scenario-quiet.gif)

*Most of a shift should look like this: people walking, no truck near them, no warning. The boxes are the board's, the scene is rendered.*

![Four views of a real warehouse. The moving forklift has a blue box in most of them, people have white ones](images/scenario-real.gif)

*A real warehouse. Look closely: the forklift loses its box now and then, and at the top of camera 1 a shelf is boxed as a person. The [results](#the-detector-on-a-real-warehouse) say how often.*

![A worker and a forklift pass each other in an open hall. Both are boxed and on the floor, and nothing turns red](images/miss.gif)

*A miss from the final test, with the board's boxes. The app sees both, but they pass 1.4 m apart, and it expected a little more room than my 1.5 m limit. The scene is rendered.*

## What you need

- A Dragonwing IQ-9075 EVK with Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device)
- A computer with [uv](https://docs.astral.sh/uv/), Python 3.12, and about 4 GB of disk (step 3 needs 1 GB more)
- A free [Qualcomm AI Hub](https://app.aihub.qualcomm.com) account
- For training: a GPU. I used a Colab T4 for about 2 hours. To skip steps 2 and 3, use the finished model in the repo, [`models/twin_s960/model.tflite`](models/twin_s960/model.tflite)

## Step 1: get the scene and its cameras

```bash
git clone https://github.com/SamuelAlexander/dragonwing-near-miss-twin && cd dragonwing-near-miss-twin
uv venv --python 3.12 && uv pip install -r requirements.txt
scripts/fetch_scene.sh
```

The last line fetches a scene of [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) (NVIDIA, CC BY 4.0), 419 MB, into `~/Datasets/smartspaces-2026`. It comes with what most CCTV footage lacks: four synced views, their calibration, and the true position of everyone on every frame.

The racks are a short list you write yourself. [`configs/warehouse_022.json`](configs/warehouse_022.json) is this scene's: a box and a height for each.

## Step 2: train the detector

![The same five seconds twice. Before: the stock model boxes a rack as a truck, and the floor turns red around a worker beside it. After: only the people are boxed and the floor stays gray](images/before-after.gif)

*Both sides show the app on boxes from the board. On the left a truck wheel sticks out of the rack: the app believed there was one inside. The scene is rendered.*

COCO has no forklift class. The training set is 44,600 pictures from the dataset's rendered warehouses, COCO photos of people, and 934 real photos, most of them with a forklift ([`train/PHOTOS.md`](train/PHOTOS.md) lists every source and license). My first detector had no real forklifts and missed a real one more than half the time.

**Not tested from start to finish:** I trained the shipped model with these scripts, but in pieces. Nobody has run the whole step in order on a fresh Colab machine yet.

![Left: three rendered warehouses, one in plain light, one in orange fog, one in purple light. Right: three real photos of forklifts. Forklifts have blue boxes, people white ones](images/training.jpg)

*What it learned from. The fog and purple light are NVIDIA's own. The renderer writes the labels, so they mark people you can hardly see.*

Labels are made on your computer; training runs on Colab:

```bash
for n in 000 002 004 006 010 011 012 013 014 015 016 020; do scripts/fetch_scene.sh Warehouse_$n none; done
.venv/bin/python train/make_labels.py ~/Datasets/smartspaces-2026 --out train/labels_hold --hold 8,9,17,18,19
train/pack.sh
```

The loop fetches the truth of 12 more scenes, 2.6 GB; Colab gets the videos itself. The real photos and my hand-checked boxes aren't in the repo. `pack.sh` works without them, with a weaker detector on real forklifts.

Upload `job.tgz` and `train/colab_setup.sh` (as `setup.sh`) to `/content`, then run [`train/colab_run.py`](train/colab_run.py) in a cell. Five epochs took just under 2 hours. When `/content/run.log` says `ALL DONE`, download `/content/runs/s960/ema.pth` and `/content/calib.tgz` into the repo folder.

**Gotcha:** Colab takes back a machine left idle for some 20 minutes. Run [`train/colab_ping.py`](train/colab_ping.py) every 15 minutes.

`--hold` keeps the hall of the final test out. On two other unseen scenes, the board's detector reaches an AP50 of 0.80 for people and 0.76 for forklifts. I wanted 0.85.

## Step 3: compile it for the NPU

```bash
git clone https://github.com/Megvii-BaseDetection/YOLOX vendor/YOLOX && git -C vendor/YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
uv venv --python 3.11 .venv-export && source .venv-export/bin/activate
uv pip install torch==2.15.0 torchvision==0.29.2 qai-hub==0.59.0 onnx==1.23.2 numpy==2.2.6 opencv-python-headless==5.1.0.95 loguru tabulate pycocotools thop psutil tqdm
qai-hub configure --api_token YOUR_TOKEN
tar xzf calib.tgz
python scripts/export_aihub.py ema.pth --calib calib --out models/twin_s960 --submit
```

The export has its own environment, because it needs PyTorch and YOLOX. It checks that the exported graph gives the trained model's boxes, then has AI Hub squeeze it to 8-bit weights and activations (w8a8) for the IQ-9075. `calib` is a folder of training pictures; they set the 8-bit ranges. I used 186, the Colab job packs 200.

**Gotcha:** don't let the graph finish the boxes. Decoded inside an 8-bit graph, as in Qualcomm's sample, a box edge can only land on multiples of 1/255 of the picture: steps of 7.5 px at 1080p. This export stops at the raw offsets and sizes, and [`app/yolox_out.py`](app/yolox_out.py) turns them into boxes.

![A person far down an aisle, with lines across the picture where the bottom of an 8-bit box can sit. Each line carries its distance on the floor: 23.6 m, 24.5 m, 25.4 m and so on](images/steps.jpg)

*A rendered scene, seen from a camera 3 m up. Move the bottom of the box by a single line, and this person stands almost a meter farther away.*

**Gotcha:** calibration pictures are training data too. My first export used some from the hall I test the warnings in. The weights had never seen them, but I threw that export away and made it again.

I ran this step again in a fresh clone, with my weights and pictures: it gave the repo's model, bit for bit.

By AP50 the 8 bits cost little: 0.80 stays 0.80 for people, and 0.77 becomes 0.76 for forklifts. The floor feels it more. On the tuning scene, forklifts within 25 m had no track 25% of the time with the trained model, and 36% with the 8-bit one.

## Step 4: run it on the board

![The board's own screen: four camera pictures on the left, the 3D floor on the right. A forklift comes around a rack, the crossing turns red and the warning count goes up](images/live.gif)

*Recorded by the board while it ran the four videos, both NPU cores and the 3D view. The four views are rendered videos, played at camera speed; I added the small "Detections from the board". This is scene 020; yours will be quieter.*

Decoding and detection run in Qualcomm's IMSDK 2.1 container. On the board, install Docker and a compiler (`moderngl` is built there), and add [Qualcomm's two files](https://imsdkdocs.qualcomm.com/archives/2.0.0/advanced/docker) that tell Docker what the container may use:

```bash
sudo apt update && sudo apt install docker.io qcom-fastrpc1 git curl python3-venv python3-dev build-essential
sudo mkdir -p /etc/cdi /etc/docker/env
BASE=https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian
sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "$BASE/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "$BASE/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
```

**Gotcha:** that server limits downloads. If a line ends with error 429, wait a few minutes and run it again.

Clone the repo on the board too; don't copy the folder, its `.venv` won't run there. Make the folder `runs/board` in it, and put step 1's `calibration.json` and four videos there, `Camera_0000.mp4` to `Camera_0003.mp4` renamed to `cam0.mp4` to `cam3.mp4`. Recording needs `gst-launch-1.0` or `ffmpeg`. Then, on the board:

```bash
python3 -m venv .venv && .venv/bin/pip install moderngl==5.13.0 numpy==2.5.5 pillow==13.0.0 scipy==1.18.1 paho-mqtt==2.2.0
app/start_container.sh
LIVE="--video runs/live/screen.mp4" app/run_all.sh models/twin_s960/model.tflite 0=person,1=forklift runs/live
```

The first start downloads the container, 4 GB on disk. After five silent minutes you get a line per camera, `30.0 fps, 0 not delivered`, a summary, and the recording. This scene is calm, so `0 alerts` is right. With a broker such as `mosquitto` on the board, add `--mqtt localhost` to `LIVE` for warnings on the topic `twin/alert`.

**Gotcha:** the dataset's videos carry the color tag `bt470bg`, and the board's hardware decoder refuses them. [`app/detect.py`](app/detect.py) relabels it on the way in. Files with an sRGB transfer tag (`iec61966-2-1`) fail too, with `Buffer pool activation failed`. Encode them again as bt601 and set the tags with ffmpeg's `setparams` filter.

## Step 5: watch the near miss again

The app logs what it knew at every step, and the replay is drawn from that log alone. To try it without a board, let the staged scene run on your computer. It needs `ffmpeg` and `mosquitto`, on Ubuntu also `mosquitto-clients`:

```bash
scripts/live_check.sh staged --staged
.venv/bin/python app/replay.py --log runs/check/staged/live.jsonl --plan configs/warehouse_022.json --out replay.mp4
```

The first command feeds the live app the boxes of a forklift and a worker who meet at a blind corner. It should print one `NEAR MISS AHEAD` line. It has no videos, so it counts every camera picture as missing. The second turns that warning into a clip from the driver's seat:

![The driver's view down an aisle, nothing but racks. The clip stops, a red figure shows through the rack on the left and the floor ahead turns red, then the view lifts off to show both](images/replay-staged.gif)

*The clip these two commands make, drawn from the app's log. The corner is my 3D drawing and its boxes are simulated, so it shows the replay and not the detector.*

## Step 6: score the warnings

```bash
scripts/fetch_scene.sh Warehouse_020 0001
.venv/bin/python scripts/score_alerts.py ~/Datasets/smartspaces-2026/val/Warehouse_020 --cams 01,05,12,16
```

The first line fetches the truth of my tuning scene and one of its videos, 381 MB. The second takes about a minute and prints a line per alert setting; at 0.7, my setting, expect 6 of 10 caught with 3 false alarms.

Without a detector's boxes this takes the true ones, shakes them by 2% and drops one in ten. That's good for tuning the logic and says nothing about the detector. With `--dets` it scores saved boxes from the board, which [`scripts/board_dets.sh`](scripts/board_dets.sh) and [`scripts/board_boxes.py`](scripts/board_boxes.py) make.

## Results

### Warnings

![Every near miss of the final test as a dot, scene by scene, placed by how early the warning came. Five have no warning, three in scene 018 came a second or less ahead](images/warnings.png)

**The app caught 15 of 20 near misses and rang 8 false alarms in 15 minutes.** That is 32 an hour, and I had set the mark at under 30, so this test is not a pass. The other two marks held: at least 14 caught, and a median warning of 2 s or more.

The hall in this test has no racks, so the score says nothing about blind corners. Those I only staged, with simulated boxes: my detector doesn't recognize the truck in my own 3D drawing.

| Scene (synthetic, 5 minutes each) | Caught | False alarms | Seconds from warning to closest moment |
|---|---|---|---|
| 017 | 6 of 10 | 3 | 3.3, 2.7, 2.6, 2.6, 2.2, 2.0 |
| 018 | 3 of 4 | 5 | 1.0, 0.3, 0.2 |
| 019 | 6 of 6 | 0 | 3.2, 3.2, 2.9, 2.7, 2.3, 2.3 |

The median warning came 2.6 s before the closest moment, and 1.4 s before the two were 1.5 m apart. Scene 018 went badly: it counts as 3 of 4, but its warnings came 0.2, 0.3 and 1.0 s ahead, too late to stop a truck.

![Every near miss of the final test placed by its closest gap. All 13 under 1.1 m were caught. The five misses all lie above that, near the 1.5 m limit](images/gaps.png)

I looked at the misses after the score was in. All five passed at 1.18 to 1.45 m, just inside my 1.5 m limit. The app had both the person and the truck on its floor each time, but its risk stayed under 70% or only touched it for a moment ([`results/final/why_missed.txt`](results/final/why_missed.txt)).

The detector never saw these scenes in training, and every box came from the board. I froze the settings and the marks first, ran the test once, and changed nothing afterwards ([`results/final/alerts.json`](results/final/alerts.json)).

**How I picked the alert setting.** I tuned on a separate 5-minute recording, scored with four sets of four cameras. It holds 12 different near misses; the sets see some of them more than once, which makes 20. The frozen settings caught 12 of those 20 with 10 false alarms. My written rule said to switch if another setting rang at least 4 fewer false alarms without losing a catch, and there was such a setting: 12 caught, 6 false. I kept the old one anyway, because the switch cut the median warning from 2.4 s to 1.4 s, below my own 2 s target. The rule should have included warning time.

### The detector on a real warehouse

![Five moments of a real warehouse seen by four cameras, with the detector's boxes: people in white, the forklift in blue](results/gate4_second_board.jpg)

The dataset has a real warehouse clip too, without any truth to score against. My first detector missed more than half of the forklift in it. Before I trained the second one, I marked that forklift by hand in all four cameras and set a pass mark: boxed in 80% of the frames it is in.

**On the board, the detector missed that mark by five frames: 79.4%, or 527 of 664.** The trained model, before it was squeezed into 8 bits, got 81% (536 of 664). Both found 28 of the 30 marked walkers and never called anything else a forklift.

The board has been scored on this clip twice. The first export got 78.8%, and I threw it away for another reason: the pictures that set its 8-bit ranges included some from the hall I test the warnings in. The second used clean pictures. I stopped there, because a third try on the same 60 seconds would prove little.

The percentage hides what goes wrong:

- **A forklift with no box.** In camera 4 it drives in from behind a rack in plain view, and for the first moments nothing marks it.
- **People who aren't there.** In camera 1 a shelf wrapped in plastic is called a person in 785 of 900 frames. The tracker bridges the gaps, so the 3D floor would show somebody standing at that shelf in 884 of 900 frames. Nobody is there.

![A real warehouse aisle with three white person boxes: one on a man, one around a whole forklift with its driver aboard and one on the plastic-wrapped edge of a shelf](images/shelf.jpg)

*Three person boxes: a man, a whole forklift and a shelf.*

The forklift stands there with its driver aboard. In 147 of 900 frames it has a person box around the whole truck, not around the driver.

### Speed on the board

Everything runs at once on the board: four 1080p videos at 30.0 fps with detection on every frame, and the 3D view at 30.0 fps. The videos play at camera speed, so 30 is their limit, not the board's.

| Median of three 40 s runs | As the board boots | CPU pinned to full speed |
|---|---|---|
| Tracking and prediction | 5.0 ms | 2.9 ms |
| Drawing the floor and the four pictures | 20.7 ms | 17.6 ms |
| From the last camera's boxes to the finished picture | 28.5 ms | 22.0 ms |

No picture was dropped in any of the six runs. The last row leaves out decoding and detection, and the picture was drawn off screen, not on a monitor.

### What else the floor tells you

![Five minutes in seven seconds: orange spots grow on the floor at the corners where warnings came, while the clocks for moving and idle forklifts run](images/heat.gif)

*Five minutes of scene 020, with the board's boxes. False alarms leave spots too, so read it as where the app rang. The scene is rendered.*

Send `heat` to the MQTT topic `twin/view` and the floor shows where the warnings came from. The status message adds how long forklifts moved and how long they stood idle, as a total and never per driver.

## Limits

The staged corner rings a single warning, but it has help: its simulated detector boxes the truck as soon as 2,000 pixels of it show. With a stricter setting of 6,700 pixels the warning still came 2.5 s ahead, but in 6 of 30 random runs the app rang a second alert, against none at 2,000 ([`results/staged_corner/threshold.txt`](results/staged_corner/threshold.txt)).

![An AI-generated picture of a yellow forklift seen from behind. The worker beside it and its driver have white person boxes, the forklift itself has none](images/behind.jpg)

*The board's boxes on a forklift seen from straight behind: its driver and the worker have them, the truck has none. The picture itself is AI-generated.*

- The score comes from synthetic video. In those scenes people sometimes walk straight through a forklift, so not all its near misses are realistic.
- The final alert score comes from scenes 017 to 019, one empty hall the detector never saw, with three cameras. It's a small, easy test: three pairs of a person and a truck make all 20 near misses, ten of them the same crossing on a loop. Everyone is within 10 m of a camera that sees them, and the trucks do about 1 m/s.
- The settings were tuned on scenes 000, 002, 004, 006 and 020 (021 is the same recording rendered again). Scene 020 is a recording the detector never saw, in a building it did see. Its alert score is a tuning score: 80% of the people boxes there are more than 20 m from the camera, so it is harder.
- On that scene, forklifts within 25 m had no track 36% of the time on the board.
- Every camera must be calibrated, and the rack map must follow when a rack moves.
- The app ignores boxes beyond 30 m: they say too little about the floor.
- On real footage the detector misses a forklift now and then and sees people in shelves (above).

## Credits

- **[PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces)**: NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Frames are shown cropped, with the app's overlay and, in the real warehouse, with heads blurred. The tables in `results/truth` are computed from its ground truth.
- **YOLOX**: Megvii, Apache-2.0. The trained model starts from its weights, and part of `train/exp.py` is adapted from it. The export wrapper is adapted from Qualcomm AI Hub Models, BSD-3-Clause.
- **[COCO 2017](https://cocodataset.org)** validation photos of people, mixed into the training set. Each photo has its own Flickr license, and most are non-commercial. The counts are in [`train/PHOTOS.md`](train/PHOTOS.md).
- **HappyWan**, a video model run through Runway, made the AI-generated clip behind the forklift picture under Limits.
- **Real forklift photos** in the training set: LOCO (TU Munich, CC0), a factory video dataset (Önal and Dandıl, CC BY 4.0), Wikimedia Commons and Open Images. Their sources, licenses and authors are in [`train/PHOTOS.md`](train/PHOTOS.md).
- **Montserrat**: Julieta Ulanovsky and contributors, SIL Open Font License.
- **[warehouse-safety-ai](https://github.com/srinivasand04/warehouse-safety-ai)** also predicts forklift and worker paths on this dataset. Worth a look for a different take on the same problem.

## License

The code is under [Apache-2.0](LICENSE).

**The trained model is for research and non-commercial use.** It starts from YOLOX's Apache-2.0 weights, but part of its training photos are non-commercial. Step 2 fetches the same photos when you train your own.

The export wrapper in `scripts/export_aihub.py` is [BSD-3-Clause](LICENSES/BSD-3-Clause-Qualcomm-AI-Hub-Models.txt). The dataset, the photos and the font keep their own licenses, listed above. The scripts that draw this page's clips and charts need my own brand files, which aren't in the repo; nothing in the six steps uses them.
