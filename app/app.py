"""PotSpotter demo: finds potholes in a street photo.

Run it with  python app.py  and open http://127.0.0.1:7860 in a browser.
The model is YOLO26l trained on Saudi street photos (3 classes) plus pothole photos from other countries and four
public road datasets, with most training photos turned at random, so upright, sideways and upside down photos all
work. The demo only shows potholes.
"""
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"  # uploads go here on disk
os.environ.setdefault("GRADIO_TEMP_DIR", str(CACHE))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage reports to Gradio or Hugging Face
os.environ.setdefault("YOLO_OFFLINE", "true")  # and none to Ultralytics

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO

MODEL_FILE = "potspotter_yolo26l.pt"  # run 10 in results/runs_overview.csv
POTHOLE = 2  # class 2 in the dataset labels, barriers (0) and sidewalks (1) are not shown
CONF = 35  # default confidence in %, best box F1 (0.709) on the 1,800 dev photos turned upright
MAX_SIDE = 1280  # bigger photos are shrunk to this first, the model works at 640 anyway
MAX_MP = 60  # pictures that are not JPEG must be under this many megapixels, bigger ones use too much memory
MAX_JPEG_MP = 250  # JPEGs load at a fraction of their size, so they can be bigger (200 MP phone photos are real)
COLOR = (0, 90, 255)  # orange red, in BGR because the drawing is done with OpenCV

Image.MAX_IMAGE_PIXELS = None  # we check the size ourselves, 200 MP phone photos are real
register_heif_opener()  # so iPhone photos (.heic) open too
model = YOLO(HERE.parent / "weights" / MODEL_FILE)
model.predict(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm up, the first call is slow


class PhotoInput(gr.Image):
    # Gradio opens the file itself before our code runs, so a file that is not a photo would crash there.
    # This gives our code the file instead, and check_photo says it is not a photo.
    def preprocess(self, payload):
        try:
            return super().preprocess(payload)
        except Exception:
            return payload.path

    def get_block_name(self):
        return "image"  # the web page draws it like a normal image box


class Percent(gr.Slider):
    # Typing in the number box sends every keystroke ("3" on the way to "30") and an empty box sends nothing.
    # Gradio shows a red Error for both, so values are kept inside the slider's range instead.
    def preprocess(self, payload):
        if payload is None:
            return self.value
        return int(min(max(round(float(payload)), self.minimum), self.maximum))

    def get_block_name(self):
        return "slider"


class TooBig(Exception):
    pass


def heading(english):
    return f"## {english}\n\n"


def load_photo(path):
    im = Image.open(path)
    mp = im.width * im.height / 1e6
    limit = MAX_MP
    if im.format in ("JPEG", "MPO") and not im.info.get("progressive"):  # MPO is a JPEG with a second picture inside
        limit = MAX_JPEG_MP
    if mp > limit:
        raise TooBig(f"It has {mp:.1f} megapixels. Please use one under {limit} megapixels.")
    im.draft("RGB", (MAX_SIDE, MAX_SIDE))  # big JPEGs load much faster this way
    im = ImageOps.exif_transpose(im)  # phones save some photos sideways with a tag saying how to turn them
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):  # 16 bit or float gray, convert would clip it to white
        a = cv2.normalize(np.asarray(im, np.float32), None, 0, 255, cv2.NORM_MINMAX)
        im = Image.fromarray(a.astype(np.uint8))
    im.thumbnail((MAX_SIDE, MAX_SIDE))  # shrink first, so the steps below use little memory
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        white = Image.new("RGBA", im.size, "white")
        im = Image.alpha_composite(white, im)  # see-through parts become white, not black
    img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    if max(img.shape[:2]) < 640:  # small pictures are made bigger so the box label fits on them
        s = 640 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s)
    return img


def draw(img, boxes, confs):
    t = max(2, round(max(img.shape[:2]) / 350))  # thicker lines on bigger pictures
    size = max(img.shape[:2]) / 700  # text about 5% of the long side, so it stays readable on a projector
    thick = max(1, round(size * 2))
    for (x1, y1, x2, y2), c in zip(boxes.astype(int), confs):
        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR, t)
        label = f"pothole {c:.0%}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        top = y1 - h - 2 * t
        if top < 0:  # no room above the box, put the label inside it
            top = y1
        left = max(0, min(x1, img.shape[1] - w - 2 * t))  # keep the whole label inside the picture
        cv2.rectangle(img, (left, top), (left + w + 2 * t, top + h + 2 * t), COLOR, -1)
        cv2.putText(img, label, (left + t, top + h + t), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick,
                    cv2.LINE_AA)


def check_photo(path, conf):
    start = time.time()
    if path is None:
        return None, "Upload or paste a street photo, or click an example."
    try:
        img = load_photo(path)
    except TooBig as e:
        return None, f"## This picture is too big\n{e}"
    except Exception:
        return None, "## That file did not open as a photo\nTry a JPG, PNG or HEIC picture."
    r = model.predict(img, conf=conf / 100, classes=[POTHOLE], imgsz=640, verbose=False)[0]
    boxes, confs = r.boxes.xyxy.numpy(), r.boxes.conf.numpy()
    draw(img, boxes, confs)
    n = len(boxes)
    if n == 0:
        text = heading("No pothole found") + f"No spot reached {conf}% confidence."
        if conf > 5:
            text += " If you can see one, move the confidence down and look again."
    else:
        text = heading(f"{n} pothole{'s' if n > 1 else ''} found")
        text += f"Highest confidence: {confs.max():.0%}."
    text += f" Checked in {time.time() - start:.1f} s."
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), text


ABOUT = """
### What this is
A YOLO26-L model trained on 22,753 Saudi street photos from the Saudi Arabia Public Roads Visual Pollution Dataset,
plus about 4,000 road photos from public datasets in other countries. During training most photos were turned by 90,
180 or 270 degrees at random, so it finds potholes whichever way a photo is turned. The demo only shows potholes.

### How well it does
On 5,363 held-out photos it scores 0.78 pothole AP50 (a box counts as right when it overlaps the real pothole by at
least half). At the default 35% it flags 80% of the photos that have a pothole and gives a false alarm on 10% of the
photos that don't. A photo takes about 0.3 s on a laptop CPU.

### What it gets wrong
- Manhole covers and drain grates are its most common false alarm.
- Patches, cracks and flat marks on the road can get a box too.
- Small and far potholes, and very dark or blurry photos, are missed more often.
"""

# The photos get the window height minus the rows above them, so the page fits without scrolling
# (checked at 1920x1080 and 1280x720 with the browser maximised).
VERDICT_H = "clamp(90px, 13vh, 130px)"  # room kept for the verdict, so the photos don't jump when it shows
OUT_H = f"max(260px, calc(100vh - 160px - {VERDICT_H}))"
IN_H = f"max(160px, calc(100vh - 285px - {VERDICT_H}))"  # shorter, the slider sits under it
CSS = f"""
#title h1 {{ display: inline; font-size: 2rem; margin: 0 0.5em 0 0; }}
#title p {{ display: inline; font-size: 1.2rem; color: var(--body-text-color-subdued); }}
#examples .gallery-item .container {{ width: clamp(60px, 5.4vw, 120px); height: auto; aspect-ratio: 4 / 3; }}
#examples .gallery-item img {{ width: 100%; height: 100%; object-fit: cover; }}
#photo-in img, #photo-out img {{ object-fit: contain; }}  /* Gradio never makes a small photo bigger, this does */
/* verdict: the heading, with the details on the line under it */
#verdict {{ min-height: {VERDICT_H}; padding-left: 22px; }}
#verdict:has(.md > *) {{ border-left: 6px solid var(--color-accent); padding-left: 16px; }}  /* bar only with text */
#verdict .md {{ display: flex; flex-wrap: wrap; align-items: baseline; column-gap: 24px; }}
#verdict h2 {{ font-size: clamp(1.8rem, 4.6vh, 3.2rem); font-weight: 800; line-height: 1.15; margin: 0 0 4px; }}
#verdict p {{ flex-basis: 100%; font-size: clamp(1rem, 2.5vh, 1.6rem); line-height: 1.35; margin: 0; }}
#about {{ max-width: 1200px; }}  /* long lines are hard to read on a wide screen */
"""

# files older than an hour are deleted, fill_width uses the whole screen width
with gr.Blocks(title="PotSpotter", fill_width=True, delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# PotSpotter\nFinds potholes in street photos.", elem_id="title")
    with gr.Tab("Photo"):
        photo_in = PhotoInput(type="filepath", image_mode=None, sources=["upload", "clipboard"],
                              label="Street photo", height=IN_H, render=False, elem_id="photo-in")
        # top row: examples on the left, verdict on the right, so after a click the verdict is still on screen
        with gr.Row():
            with gr.Column(scale=2):
                examples = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))
                if examples:
                    gr.Examples(examples=examples, inputs=photo_in, label="Examples", elem_id="examples")
            with gr.Column(scale=3):
                photo_text = gr.Markdown(elem_id="verdict")
        # second row: the two photos side by side, the result gets more of the width
        with gr.Row():
            with gr.Column(scale=2):
                photo_in.render()
                photo_conf = Percent(5, 95, value=CONF, step=5, label="Confidence (%)",
                                     info="Lower finds more potholes but also more false alarms")
            with gr.Column(scale=3):
                photo_out = gr.Image(label="What the model found", interactive=False, height=OUT_H, format="jpeg",
                                     buttons=["download", "fullscreen"], elem_id="photo-out")
    with gr.Tab("About"):
        gr.Markdown(ABOUT, elem_id="about")

    # both photo events share one queue so the model is never used by two requests at once
    photo_args = [photo_in, photo_conf]
    photo_in.change(check_photo, photo_args, [photo_out, photo_text], concurrency_id="photo")
    photo_conf.change(check_photo, photo_args, [photo_out, photo_text], concurrency_id="photo",
                      trigger_mode="always_last")

if __name__ == "__main__":
    demo.queue().launch(max_file_size="300mb", css=CSS,
                        theme=gr.themes.Soft(primary_hue="orange", text_size=gr.themes.sizes.text_lg))
