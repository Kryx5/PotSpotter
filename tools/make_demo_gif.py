"""Makes assets/demo.gif: each example photo is shown plain, then with the model's pothole boxes at 35%.

Usage: python3 make_demo_gif.py   (run from the repo root)
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["8_uk_water_filled", "12_saudi_two_potholes", "1_saudi_two_potholes", "13_saudi_road_two_potholes",
         "9_saudi_crumbling", "14_saudi_two_by_car", "11_saudi_by_curb"]
W, H = 800, 600  # canvas
COLOR = (0, 90, 255)  # same orange red as the app, BGR

model = YOLO(ROOT / "weights" / "potspotter_yolo26l.pt")


def draw(img, boxes, confs):
    t = max(2, round(max(img.shape[:2]) / 350))
    size = max(img.shape[:2]) / 700
    thick = max(1, round(size * 2))
    for (x1, y1, x2, y2), c in zip(boxes.astype(int), confs):
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR, t)
        label = f"pothole {c:.0%}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        top = y1 - h - 2 * t if y1 - h - 2 * t >= 0 else y1
        left = max(0, min(x1, img.shape[1] - w - 2 * t))
        cv2.rectangle(img, (left, top), (left + w + 2 * t, top + h + 2 * t), COLOR, -1)
        cv2.putText(img, label, (left + t, top + h + t), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick,
                    cv2.LINE_AA)


def crop_4x3(h, w, boxes):
    """a 4:3 window that keeps every box whole, as close to the boxes' middle as it can (None if it can't)"""
    if boxes.size:
        x1, y1, x2, y2 = boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()
    else:
        x1, y1, x2, y2 = w / 2, h / 2, w / 2, h / 2
    if w / h > 4 / 3:
        cw = round(h * 4 / 3)
        if x2 - x1 > cw:
            return None
        x0 = int(min(max((x1 + x2) / 2 - cw / 2, 0), w - cw))
        x0 = int(min(max(x0, x2 - cw), x1))  # make sure the boxes stay inside
        return x0, 0, x0 + cw, h
    ch = round(w * 3 / 4)
    if y2 - y1 > ch:
        return None
    y0 = int(min(max((y1 + y2) / 2 - ch / 2, 0), h - ch))
    y0 = int(min(max(y0, y2 - ch), y1))
    return 0, y0, w, y0 + ch


def on_canvas(img):
    s = min((W - 20) / img.shape[1], (H - 20) / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    canvas = np.full((H, W, 3), 27, np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


frames, times = [], []
for name in ORDER:
    img = cv2.imread(str(ROOT / "app" / "examples" / f"{name}.jpg"))
    if max(img.shape[:2]) < 640:  # like the app: small photos are made bigger so the labels fit
        s = 640 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s)
    r = model.predict(img, conf=0.35, classes=[2], imgsz=640, verbose=False)[0]
    boxes = r.boxes.xyxy.numpy()
    win = crop_4x3(*img.shape[:2], boxes)  # fill the frame instead of leaving borders
    if win:
        img = img[win[1]:win[3], win[0]:win[2]].copy()
        boxes = boxes - np.array([win[0], win[1], win[0], win[1]], np.float32)
    boxed = img.copy()
    draw(boxed, boxes, r.boxes.conf.numpy())
    print(name, [f"{c:.0%}" for c in r.boxes.conf.numpy()])
    frames += [on_canvas(img), on_canvas(boxed)]
    times += [700, 1900]

out = ROOT / "assets" / "demo.gif"
out.parent.mkdir(exist_ok=True)
pal = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
pal[0].save(out, save_all=True, append_images=pal[1:], duration=times, loop=0, optimize=True)
print(out, round(out.stat().st_size / 1e6, 2), "MB")
