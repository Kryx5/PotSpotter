"""Scores one model on a held-out photo set: pothole AP50 with a bootstrap range, plus numbers at the demo confidence.

The model looks at every photo once (confidence 0.001, potholes only), and all boxes are saved, so the numbers can
be worked out again without running the model. A box is correct when it overlaps an unused real pothole box with
IoU 0.5 or more (highest IoU first, like Ultralytics). AP50 uses 101 recall points like Ultralytics.
The 95% ranges come from drawing the photos again with replacement 2000 times.
Size groups use the real box's area in the original photo: small under 32x32 px, medium up to 96x96, large above.

Usage: python3 score_heldout.py MODEL.pt IMAGES_DIR LABELS_DIR OUT_PREFIX [--list STEMS.txt] [--conf 0.35] [--cls 2]
       [--model-cls N] [--imgsz 640] [--device cpu]
--cls is the pothole class in the labels; --model-cls is the model's own pothole class (or several, comma
separated), for models with other class lists (it defaults to --cls).
Writes OUT_PREFIX_preds.npz and OUT_PREFIX_summary.csv, never overwrites.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

args = sys.argv[1:]
opt = lambda k, d: args[args.index(k) + 1] if k in args else d
model_path, img_dir, lab_dir, prefix = args[0], Path(args[1]), Path(args[2]), args[3]
conf_cut, cls = float(opt("--conf", 0.35)), int(opt("--cls", 2))
model_cls = [int(c) for c in opt("--model-cls", str(cls)).split(",")]  # one class or several, like 1,2
imgsz = int(opt("--imgsz", 640))
device = opt("--device", "cpu")  # "0" for the first GPU
preds_file, summary_file = Path(prefix + "_preds.npz"), Path(prefix + "_summary.csv")
if summary_file.exists():
    sys.exit(f"{summary_file} already exists, pick a new name")

if "--list" in args:
    stems = [l.strip() for l in Path(opt("--list", "")).read_text().splitlines() if l.strip()]
    photos = [img_dir / f"{s}.jpg" for s in stems]
else:
    photos = sorted(img_dir.glob("*.jpg"))


def real_boxes(p, w, h):
    lab = lab_dir / f"{p.stem}.txt"
    rows = [l.split() for l in (lab.read_text().splitlines() if lab.exists() else []) if l.strip()]
    b = [[(float(x) - float(bw) / 2) * w, (float(y) - float(bh) / 2) * h, (float(x) + float(bw) / 2) * w,
          (float(y) + float(bh) / 2) * h] for c, x, y, bw, bh in (r[:5] for r in rows) if int(c) == cls]
    return np.array(b, float).reshape(-1, 4)


if preds_file.exists():
    z = np.load(preds_file, allow_pickle=True)
    data = list(z["data"])
    print("reusing", preds_file)
else:
    from ultralytics import YOLO
    model = YOLO(model_path)
    data = []
    for i, p in enumerate(photos):
        r = model.predict(str(p), conf=0.001, classes=model_cls, imgsz=imgsz, device=device, verbose=False)[0]
        h, w = r.orig_shape
        data.append((p.stem, w, h, real_boxes(p, w, h), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        if i % 500 == 0:
            print(i, "of", len(photos), "photos done", flush=True)
    np.savez_compressed(preds_file, data=np.array(data, dtype=object))


def iou_matrix(gt, pr):
    x1 = np.maximum(gt[:, None, 0], pr[None, :, 0])
    y1 = np.maximum(gt[:, None, 1], pr[None, :, 1])
    x2 = np.minimum(gt[:, None, 2], pr[None, :, 2])
    y2 = np.minimum(gt[:, None, 3], pr[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area(gt)[:, None] + area(pr)[None, :] - inter)


def match(gt, pr):
    """correct flag per predicted box, and for each real box the index of the box that found it (or -1)"""
    ok, found = np.zeros(len(pr), bool), np.full(len(gt), -1)
    if len(gt) and len(pr):
        iou = iou_matrix(gt, pr)
        m = np.argwhere(iou >= 0.5)
        if len(m):
            m = m[np.argsort(-iou[m[:, 0], m[:, 1]], kind="stable")]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            ok[m[:, 1]] = True
            found[m[:, 0]] = m[:, 1]
    return ok, found


# per photo: scores, correct flags, real box count, real box areas, which real boxes are found at the cut
rows = []
for stem, w, h, gt, pr, cf in data:
    order = np.argsort(-cf, kind="stable")
    pr, cf = pr[order], cf[order]
    ok, _ = match(gt, pr)
    keep = cf >= conf_cut
    _, found_cut = match(gt, pr[keep])
    areas = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) if len(gt) else np.zeros(0)
    rows.append((cf, ok, len(gt), areas, found_cut >= 0, keep.sum(), (ok & keep).sum()))

AP_X = np.linspace(0, 1, 101)


def scores(idx):
    conf = np.concatenate([rows[i][0] for i in idx])
    ok = np.concatenate([rows[i][1] for i in idx])
    n_gt = sum(rows[i][2] for i in idx)
    order = np.argsort(-conf, kind="stable")
    tp, fp = np.cumsum(ok[order]), np.cumsum(~ok[order])
    recall, precision = tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1)
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    np.maximum.accumulate(mpre[::-1], out=mpre[::-1])
    ap = mpre[1 + np.searchsorted(recall, AP_X)].mean()
    kept = sum(rows[i][5] for i in idx)
    tp_cut = sum(rows[i][6] for i in idx)
    p = tp_cut / kept if kept else 0.0
    r = tp_cut / n_gt if n_gt else 0.0
    f1 = 2 * tp_cut / (kept + n_gt) if kept + n_gt else 0.0
    pot = [i for i in idx if rows[i][2] > 0]
    clean = [i for i in idx if rows[i][2] == 0]
    hit = np.mean([rows[i][5] > 0 for i in pot]) if pot else 0.0
    hit_right = np.mean([rows[i][4].any() for i in pot]) if pot else 0.0
    alarm = np.mean([rows[i][5] > 0 for i in clean]) if clean else 0.0
    return dict(ap50=ap, precision=p, recall=r, f1=f1, photos_flagged=hit, photos_found_right=hit_right,
                false_alarm_photos=alarm)


everything = np.arange(len(rows))
point = scores(everything)
rng = np.random.default_rng(0)
draws = pd.DataFrame([scores(rng.integers(0, len(rows), len(rows))) for _ in range(2000)])

out = []
for k, v in point.items():
    lo, hi = np.percentile(draws[k], [2.5, 97.5])
    out.append([k, round(v, 3), round(lo, 3), round(hi, 3)])
areas = np.concatenate([r[3] for r in rows])
found = np.concatenate([r[4] for r in rows])
for name, lo_a, hi_a in [("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, np.inf)]:
    s = (areas >= lo_a) & (areas < hi_a)
    out.append([f"recall at cut, {name} boxes ({s.sum()})", round(found[s].mean(), 3) if s.any() else None, None, None])
n_pot = sum(r[2] > 0 for r in rows)
out.append(["photos (with pothole / without)", f"{len(rows)} ({n_pot} / {len(rows) - n_pot})", None, None])
out.append(["real pothole boxes", int(sum(r[2] for r in rows)), None, None])
out.append(["confidence cut", conf_cut, None, None])
df = pd.DataFrame(out, columns=["score", "value", "95% low", "95% high"])
df.to_csv(summary_file, index=False)
print("model:", model_path)
print(df.to_string(index=False))
