# PotSpotter: A Pothole Detection Model for Street Photos

![PotSpotter finding potholes in example photos](assets/demo.gif)

A YOLO26-L detector trained on 22,753 street photos that citizens sent to Saudi municipalities, plus about 4,000
road photos from public datasets in other countries.

- **0.78 pothole AP50** on 5,363 held-out photos (95% range 0.77 to 0.79)
- **Flags 80% of photos that have a pothole**, with a false alarm on 10% of photos that don't
- **Works whichever way the photo is turned**: AP50 0.781 on the test photos as stored and 0.780 with every photo turned 90°
- **About 0.3 s a photo on a laptop CPU**, no GPU needed

## The problem

Every pothole report in Saudi Arabia starts as a photo. People send them through the Balady app, and the amanahs
handled about 1.2 million visual distortion reports in 2024, potholes among them. Each one needs checking. A model
like this could look at every photo as it arrives, confirm there's a pothole and show where it is, so staff can get
to the real ones first.

## Try it

```bash
git clone https://github.com/Kryx5/PotSpotter && cd PotSpotter/app
python -m venv .venv && .venv/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Then open http://127.0.0.1:7860, drop in a street photo or click an example. The confidence slider trades missed
potholes for false alarms. On Windows use `.venv\Scripts\pip` and `.venv\Scripts\python`.

Or in Python, from the repo root:

```python
from ultralytics import YOLO
model = YOLO("weights/potspotter_yolo26l.pt")
result = model.predict("street.jpg", conf=0.35, classes=[2])[0]  # class 2 is pothole
```

## How it was built

**Data.** The Saudi Arabia Public Roads Visual Pollution Dataset (31,795 labelled photos, 3 classes: barriers,
broken sidewalks, potholes). Its official validation split shares photos with training (1,158 exact copies, plus
photos from the same reports), so it was re-split: photos are grouped by report number and by file hash, and no
group crosses between train, dev and test. That leaves 22,753 photos for training, 1,800 for a dev set used to pick
settings, and 5,363 for the test. The 1,879 validation photos linked to training are left out.
[`data/splits.csv`](data/splits.csv) has the split for every photo (`use` is train, dev or val, and the test photos
are the val photos with `part` = clean).

**Model.** YOLO26-L from COCO weights, 50 epochs at 640 px, batch 32, MuSGD, about 2.6 hours on one A100. The best
epoch and the 35% confidence were picked on dev. Most photos in the dataset are stored turned 90°, while phone
uploads are upright, so 75% of training photos were turned 90°, 180° or 270° at random. Training also added 771
pothole photos from the UK, Rome and the web, and 3,355 photos from four public road datasets (Slovakia, Beijing,
India, and a Lithuanian set that includes South African road frames), many with manhole covers and no potholes.

## What made a difference

Ten training runs, one change at a time where possible. Pothole AP50:

| Run | Model | What changed | Dev, as stored | Dev, turned 90° | Test (5,363) | Outside photos (779) |
|---|---|---|---|---|---|---|
| 1 | YOLO26s | baseline, 3 classes | 0.789 | 0.547 | 0.779 | 0.489 |
| 7 | YOLO26s | run 1 with another seed | 0.790 | 0.533 | 0.782 | |
| 2 | YOLO26s | potholes only | | | 0.765 | |
| 3 | YOLO26s | potholes only + 1,576 outside photos | | | 0.767 | |
| 4 | YOLO26m | medium model | 0.789 | 0.519 | 0.782 | 0.492 |
| 5 | YOLO26l | large model | 0.808 | 0.506 | 0.779 | 0.478 |
| 6 | YOLO26s | turned training photos | 0.763 | 0.762 | 0.761 | 0.466 |
| 9 | YOLO26s | turned + 771 outside photos | 0.758 | 0.761 | 0.766 | 0.531 |
| 8 | YOLO26l | turned + 771 outside photos | 0.771 | 0.769 | 0.766 | 0.551 |
| 10 | YOLO26l | run 8 + 3,355 public road photos | 0.772 | 0.765 | 0.777 | 0.569 |

Run 10 is the model in this repo. It ties run 8 on Saudi photos and was picked because it does much better on other
roads (see below). 56 of the 779 outside photos come from the same drives as run 10's extra photos; on the other
723 its gain over run 8 is small (+0.009, 95% range -0.004 to +0.023).

- **Turning the training photos** makes the score the same at every angle: a model trained on the photos as stored
  drops from 0.79 to about 0.53 when the dev photos are turned, and the turned model stays at 0.76 at all four
  angles (runs 7 and 6). On the outside photos, which were upright to begin with, it was not better.
- **A bigger model did not help** on Saudi photos (small and large tie, runs 9 and 8). Large did a little better on
  photos from other countries.
- **The public road photos** made run 10 work on very different roads: on 344 held-out photos from three of those
  datasets it scores 0.705, against 0.089 for run 8, and it stopped calling their manhole covers potholes (a false
  box on 4 of 225 manhole photos, against 103).
- **Seed noise** is small: runs 1 and 7 differ by 0.003 on the test set and up to 0.014 on dev.

The test column is "as stored". All ten runs were scored on the test set; epochs and the confidence were chosen on
dev.
Full numbers: [`results/runs_overview.csv`](results/runs_overview.csv),
[`results/pothole_by_val_part.csv`](results/pothole_by_val_part.csv).

## Compared with public models

The three most-downloaded pothole models on Hugging Face, the most-starred GitHub pothole project that ships a model,
and two more, all scored with the same scorer on the same held-out photos, each at the image size it was trained at.
AP50:

| Model | Popularity (Dec 2026) | Test photos | Turned 90° | UK, Rome, web (779) | Lithuania, RoadAb, SVRDD (344) | India dashcam (150) |
|---|---|---|---|---|---|---|
| **PotSpotter** (YOLO26-L) | | **0.781** | **0.780** | 0.582 | **0.705** | 0.188 |
| [Samdutse](https://huggingface.co/Samdutse/pothole-yolov8) (YOLOv8s) | Hugging Face #1, 474 downloads | 0.249 | 0.344 | **0.594** | 0.325 | **0.487** |
| [Logesshhh](https://huggingface.co/Logesshhh/road-anomaly-pothole-yolov8m) (YOLOv8m) | Hugging Face #2, 453 | 0.164 | 0.299 | 0.513 | 0.094 | 0.048 |
| [SPatel02](https://huggingface.co/SPatel02/pothole-detection-yolo11) (YOLO11n) | Hugging Face #3, 360 | 0.180 | 0.238 | 0.496 | 0.075 | 0.069 |
| [lukekratz](https://github.com/lukekratz/raspberry-pi-5-hailo-8-pothole-detection-system) (YOLOv8s) | GitHub, 146 stars | 0.198 | 0.232 | 0.562 | 0.131 | 0.034 |
| [vinothvikas](https://huggingface.co/vinothvikas1987/pothole-detection-yolov8) (YOLOv8s) | Hugging Face, 273 | 0.125 | 0.201 | 0.294 | 0.199 | *0.653* |
| [dronefreak](https://huggingface.co/dronefreak/rdd2022-yolo26s) (YOLO26s) | Hugging Face, 106 | 0.011 | 0.019 | 0.016 | 0.000 | *0.003* |

- **On the photos it was built for, it wins by a wide margin:** 0.78 on the 5,363 test photos (95% range 0.77 to
  0.79), more than double the best public model, 0.34 (0.33 to 0.36).
- **Away from those photos, each model does best on photos like its own.** PotSpotter was trained on other photos
  from the sources in the UK and Lithuania columns, and the public models were not. There it is level with the best of
  them on UK, Rome and web photos (the ranges overlap) and well ahead on the other three sets. On the India dashcam
  photos, which neither PotSpotter nor the first four public models trained on, Samdutse is far ahead. PotSpotter is
  not a pothole detector for every kind of camera.
- Some public models may have seen some test photos: Samdutse was trained on a Smartathon pothole set (a Saudi
  contest) whose sources aren't documented, and the web photos and the UK set are spread across many public pothole
  collections. Any overlap raises their score, not PotSpotter's.
- The two RDD2022 models (in italics) were trained on the India photos. They come from a copy of RDD2022 where the
  class named "pothole" holds faded road markings (0.84 and 0.72 on those boxes), so vinothvikas is scored with its
  class "Other", which finds potholes, and dronefreak has no class left that does. lukekratz names its classes "0"
  and "object", and its own code calls both a pothole, so both count.
- Two more were looked at and not run: keremberke's YOLOv8 pothole models (Hugging Face flags the file as unsafe)
  and FarzadNekouee's (GitHub, 60 stars). Both files rebuild code through `dill` when loaded. Every model that was
  run passed a scan of its file first.
- Each dataset draws pothole boxes its own way, so part of every gap is box style. Full numbers, ranges, sources and
  licences: [`results/public_models_comparison.csv`](results/public_models_comparison.csv), and by photo source:
  [`results/public_models_by_source.csv`](results/public_models_by_source.csv).

## Where it struggles

![Two false alarms and two misses from the test photos](assets/failures.jpg)

- Manhole covers and drain grates fool it often: they are 9 of its 24 most confident false alarms on the test
  photos (sorted by eye). Patches, cracks and flat marks make up most of the rest, and 3 look like real potholes
  the labels missed.
- Small and far potholes are missed more often: at 35% it finds 27% of the 122 small pothole boxes (under 32×32 px),
  60% of medium and 70% of large ones.
- Very dark or blurry photos hide potholes.
- It was trained on still photos. On video it checks each frame on its own, so boxes can flicker.

## Evaluation details

- Scores come from [`tools/score_heldout.py`](tools/score_heldout.py): IoU 0.5 matching and 101-point AP like
  Ultralytics, with 95% ranges from 2,000 bootstrap draws over photos. Results are in [`results/`](results/).
- At 35% on the test photos as stored: box precision 0.766, recall 0.649. A correct box lands on 72% of the photos
  that have a pothole (the 80% above counts any box).
- This scorer gives run 10 0.781 on the test photos, while Ultralytics' own validation gives 0.777 (the table
  above). The small gap comes from small differences in how the two compute AP.
- **Label quality caps the score.** Most of the dataset's boxes were drawn by a detector and then checked. On 281
  test photos relabelled with a stricter rule (only real holes, every pothole boxed), the same model scores 0.559
  instead of 0.773 against the original boxes. The strict labels were drafted automatically, and 83 of the 281
  photos were checked by hand.
- The drop for models trained without turning is measured against the dataset's own boxes. Against the strict
  labels it is much smaller (run 1: 0.525 as stored, 0.521 turned), so part of it is about matching the original
  box style.

## Data and credits

- AlElaiwi et al., Saudi Arabia Public Roads Visual Pollution Dataset, Mendeley Data v5, 2023,
  doi:10.17632/bb7b8vtwry.5 (CC BY 4.0). Data article: Data in Brief 50, 109491, 2023.
- Dib, Sirlantzis and Howells, Data in Brief 48, 109206, 2023 (CC BY 4.0). UK photos.
- Giordani, Arcioni, Gil-Martín and Marini, Road Damage Dataset, Zenodo, doi:10.5281/zenodo.17834373 (CC BY 4.0). Rome photos.
- Chitale et al., IVCNZ 2020, github.com/jaygala24/pothole-detection (MIT). Web photos.
- Bučko, Lieskovská, Zábovská and Zábovský, Sensors 22, 8878, 2022. Slovakia.
- Ren et al., SVRDD, Scientific Data 2024, doi:10.1038/s41597-024-03263-7 (CC BY 4.0). Beijing, photos without potholes only.
- Puneet et al., RoadAb-India 2026, doi:10.5281/zenodo.21701636. India.
- Šabanovič, Road Surface Irregularities Dataset, Zenodo 18789662 (CC BY 4.0), which includes South African frames
  from Nienaber, Booysen and Kroon (SATC 2015) and Nienaber, Kroon and Booysen (IEEE CIVTS 2015), shared without a
  formal licence with a request to cite them.

Only parts of these sets were used, and the photos were resized and some turned. No training photos are in this
repo. The example photos and the demo GIF use held-out photos from the Saudi and UK sets, which the model never
trained on.

Started as a three-person university group project. This repo has the model, data split, evaluation and demo.

The 1.2 million figure is from the Ministry of Municipalities and Housing's 2024 review, reported by the Saudi Press
Agency on 5 January 2025.

Not affiliated with the Ministry of Municipalities and Housing or the Balady platform.

## License

AGPL-3.0, because the model is trained with [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.
