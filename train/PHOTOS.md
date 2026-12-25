# Real photos in the training data

The first detector learned forklifts from rendered warehouses only and missed most of a real reach truck. The second run adds the forklift and warehouse photos below; photos of people from COCO were in both runs. None of the files is in this repo. Three LOCO pictures (CC0) are shown in `images/training.jpg`. Only the boxes on the forklift and warehouse photos and this list were made by us, and the boxes are not in the repo either, so the set cannot be rebuilt exactly. `photos_commons.py` and `photos_openimages.sh` fetch the web photos, `photos_label.py` drafts the boxes, `photos_check.py` applies our corrections and `photos_pack.py` packs them; the usage line of each is at its top.

| Source | License, read on 24 Dec 2026 | Pictures | Forklift boxes | Person boxes | Times an epoch |
|---|---|---|---|---|---|
| [LOCO](https://github.com/tum-fml/loco), pictures with a forklift | CC0 1.0 (its `LICENSE`) | 433 | 568, LOCO's own | 167, drafted | 10 |
| LOCO, pictures without a truck | CC0 1.0 | 300 | 0 | 47, drafted | 4 |
| [Video Dataset for Safe and Unsafe Behaviours](https://data.mendeley.com/datasets/xjmtb22pff/1), frames of the clips with a forklift, from the [Voxel51 copy](https://huggingface.co/datasets/Voxel51/Safe_and_Unsafe_Behaviours) | CC BY 4.0 (its record and the copy's card) | 159 | 159, drafted | 202, drafted | 4 |
| [Wikimedia Commons](https://commons.wikimedia.org), 26 with a forklift and 9 warehouses without | public domain, CC0 or CC BY, per picture | 35 | 30, drafted | 49, drafted | 5 |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), pictures labeled "Forklift truck" | CC BY 2.0, per picture | 7 | 7, drafted | 6, drafted | 5 |

934 pictures, 6,376 an epoch. The licenses of these 934 allow training and a public model. People in the factory clips could be recognised, so we show no frame of them anywhere.

## Photos of people from COCO

| Source | License, read on 25 Dec 2026 | Pictures | Times an epoch |
|---|---|---|---|
| [COCO 2017](https://cocodataset.org), validation photos with a person, without a truck and without a crowd box | a Creative Commons license per photo, most of them non-commercial | 2,331 | 3 |

COCO's own list gives each photo's license: 709 BY-NC-SA, 622 BY-NC-ND, 419 BY, 271 BY-NC, 184 BY-SA, 123 BY-ND, and 3 with no known restrictions.
So 1,602 are non-commercial, 893 share-alike and 745 no-derivatives; the groups overlap ([`results/coco_licenses.json`](../results/coco_licenses.json)). `prepare.py` fetches and picks them. The boxes are COCO's own, by the COCO Consortium, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([terms of use](https://cocodataset.org/#termsofuse)). No COCO photo or box is in this repo.

**That is why the trained model is shared for research and non-commercial use only.** It starts from YOLOX's Apache-2.0 weights.

## Credits
- Web photos: title, author, license and link of each in [`photos_web.csv`](photos_web.csv).
- COCO: Common Objects in Context. T.-Y. Lin et al., ECCV 2014.
- LOCO: Logistics Objects in Context. C. Mayershofer, D.-M. Holm, B. Molter, J. Fottner, ICMLA 2020.
- Video dataset for the detection of safe and unsafe behaviours in workplaces. O. Önal, E. Dandıl, Data in Brief 56 (2024) 110756, [doi](https://doi.org/10.1016/j.dib.2024.110756). Changed by us: single frames, boxes added.

## How the boxes were made
1. `photos_label.py` drafts people and forklifts with [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) (Apache 2.0).
2. We looked at every picture on contact sheets. `photos_check.py` holds the result as rules: 16 LOCO pictures dropped, two machines in the factory that are no trucks, and 13 factory frames where the box sat on the load or on a machine.
   From about 300 web photos we kept 42: every truck in view well boxed, or a warehouse without one, and a license line.
3. `photos_pack.py` scales them to 1280 px and writes COCO labels.

Two known flaws: some factory boxes include the crates on the forks and some do not, and small people far away in LOCO have no box.

## Nothing we judge on is in here
`photos_compare.py` compares every photo with the key frames of 15 videos we judge on (the real clips 026 and 027 and the synthetic scene 022; `results/dev/photos_compare.json`). The closest pair is 14 of 64 bits apart, and the eight closest pairs show different places.
As a check, 45 frames of those videos were cropped, brightened and compressed: 44 come back within 12 bits, the last at 14. Scenes 020 and 021 are rendered and were not compared: all photos here are real.

## Left out
Of the forklift and warehouse photos: share-alike ones, because it is not settled whether that reaches a trained model; and two popular forklift sets, a 421-picture one on Roboflow and a "CC0" one on Kaggle, because their pictures seem to come from ImageNet.
