"""
Turn hand-annotated camera trap frames (YOLO labels) into classifier crops for SINClassifierV3.

Input (YOLO_ROOT in classify/config_classify.yaml), as delivered by NParks:
    <YOLO_ANN_DIR>/<species>/images/<stem>.jpg   frames extracted from videos at 1 fps
    <YOLO_ANN_DIR>/<species>/labels/<stem>.txt   one YOLO line per box: class x_c y_c w h (0-1)
    <YOLO_CLASSES>                               YOLO class list, one name per line
    <YOLO_METADATA>                              sheet 'metadata', one row per frame (stem, species,
                                                 siteID, card, date, time, videoID, frameID,
                                                 camera_type, within_BBNC)

Output (<YOLO_ROOT>/<YOLO_CROPS_DIR>), laid out like the Camphora crops (one folder per video):
    <VidKey>/<stem>_cropNN.jpg   one crop per 'animal' box, no padding (as sv.crop_image)
    crops_index.csv              one row per crop: absolute path, frame metadata, box in pixels
    crops_summary.csv            frames, crops and small crops per species

VidKey = {card}_{date}_{time}_{videoID}, i.e. the stem without its _frameNN suffix.

Checks (the script stops before cropping if any of the first five is found):
    image without a label file, label file without an image, frame not in the metadata,
    species folder that disagrees with the metadata, label line that is not 5 numbers;
    zero-size boxes and boxes of other classes are skipped and counted; boxes reaching past the
    image are clipped and counted. Copies named '<stem> (1).jpg', '.DS_Store' and per-folder
    classes.txt files are ignored.

Re-running is safe: crops that already exist are not written again, and the index is rebuilt.

Usage, from the root of this repository:
    python classify/yolo_to_crops.py                # check, then crop everything
    python classify/yolo_to_crops.py --check-only   # check only, write nothing
    python classify/yolo_to_crops.py --species "Nycticebus coucang" --out D:/tmp/crops_test
"""
import os
import re
import sys
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import yaml
import pandas as pd
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    tqdm = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUP_RE = re.compile(r" \(\d+\)$")
META_COLS = ["stem", "species", "siteID", "card", "date", "time", "videoID", "frameID",
             "camera_type", "within_BBNC"]
FATAL = ["missing_images_or_labels_folder", "image_without_label", "label_without_image",
         "frame_not_in_metadata", "species_mismatch", "malformed_label_line",
         "metadata_frame_without_image"]
SMALL_PX = 32


def load_metadata(path):
    """Metadata as a dict stem -> row, with VidKey checked against the stem."""
    df = pd.read_excel(path, sheet_name="metadata", dtype=str)
    missing = [c for c in META_COLS if c not in df.columns]
    if missing:
        sys.exit("Metadata is missing columns: {}".format(", ".join(missing)))
    df = df[META_COLS].apply(lambda s: s.str.strip())
    if df["stem"].duplicated().any():
        sys.exit("Metadata has {} duplicated stems".format(df["stem"].duplicated().sum()))
    df["VidKey"] = df["card"] + "_" + df["date"] + "_" + df["time"] + "_" + df["videoID"]
    bad = df[df["stem"] != df["VidKey"] + "_frame" + df["frameID"]]
    if len(bad):
        sys.exit("{} metadata stems do not match card_date_time_videoID_frameNN, e.g. {}".format(
            len(bad), bad["stem"].iloc[0]))
    return df.set_index("stem").to_dict("index")


def read_classes(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def scan(ann_dir, meta, animal_id, species=None):
    """Pair images with labels, check them, and return the frames to crop."""
    frames, problems, counts = [], defaultdict(list), Counter()
    folders = sorted(d for d in os.listdir(ann_dir)
                     if os.path.isdir(os.path.join(ann_dir, d)) and not d.startswith((".", "_")))
    if species:
        unknown = sorted(set(species) - set(folders))
        if unknown:
            sys.exit("No such species folder: {}".format(", ".join(unknown)))
        folders = [d for d in folders if d in species]
    seen = set()
    for sp in folders:
        idir = os.path.join(ann_dir, sp, "images")
        ldir = os.path.join(ann_dir, sp, "labels")
        if not (os.path.isdir(idir) and os.path.isdir(ldir)):
            problems["missing_images_or_labels_folder"].append(sp)
            continue
        imgs, labs = {}, {}
        for f in os.listdir(idir):
            stem, ext = os.path.splitext(f)
            if f == ".DS_Store" or DUP_RE.search(stem) or ext.lower() != ".jpg":
                counts["ignored_files"] += 1
                continue
            imgs[stem] = f
        for f in os.listdir(ldir):
            stem, ext = os.path.splitext(f)
            if f in (".DS_Store", "classes.txt") or DUP_RE.search(stem) or ext != ".txt":
                counts["ignored_files"] += 1
                continue
            labs[stem] = f
        problems["image_without_label"] += [f"{sp}/{s}" for s in sorted(set(imgs) - set(labs))]
        problems["label_without_image"] += [f"{sp}/{s}" for s in sorted(set(labs) - set(imgs))]
        for stem in sorted(set(imgs) & set(labs)):
            if stem not in meta:
                problems["frame_not_in_metadata"].append(f"{sp}/{stem}")
                continue
            seen.add(stem)
            if meta[stem]["species"] != sp:
                problems["species_mismatch"].append(
                    "{}/{} (metadata: {})".format(sp, stem, meta[stem]["species"]))
            boxes = []
            with open(os.path.join(ldir, labs[stem]), encoding="utf-8") as fh:
                lines = [l.strip() for l in fh if l.strip()]
            for line in lines:
                parts = line.split()
                try:
                    if len(parts) != 5:
                        raise ValueError
                    cls = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    problems["malformed_label_line"].append(f"{sp}/{stem}: {line}")
                    continue
                counts["boxes"] += 1
                if cls != animal_id:
                    counts["skipped_non_animal_box"] += 1
                elif w <= 0 or h <= 0:
                    counts["skipped_zero_size_box"] += 1
                else:
                    boxes.append((xc, yc, w, h))
            if boxes:
                frames.append((sp, stem, os.path.join(idir, imgs[stem]), boxes))
            else:
                counts["frames_without_usable_box"] += 1
    if not species:
        problems["metadata_frame_without_image"] = sorted(set(meta) - seen)
    counts["frames"] = len(frames)
    return frames, problems, counts


def to_pixels(box, W, H):
    """YOLO (centre, size) in 0-1 -> integer x1, y1, x2, y2 clipped to the image."""
    xc, yc, w, h = box
    raw = [round((xc - w / 2) * W), round((yc - h / 2) * H),
           round((xc + w / 2) * W), round((yc + h / 2) * H)]
    x1, y1 = max(0, raw[0]), max(0, raw[1])
    x2, y2 = min(W, raw[2]), min(H, raw[3])
    return x1, y1, x2, y2, (x1, y1, x2, y2) != tuple(raw)


def crop_frame(item, meta, out_root, quality):
    sp, stem, img_path, boxes = item
    m = meta[stem]
    rows = []
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        for k, box in enumerate(boxes):
            x1, y1, x2, y2, clipped = to_pixels(box, W, H)
            if x2 <= x1 or y2 <= y1:
                continue
            out = os.path.join(out_root, m["VidKey"], "{}_crop{:02d}.jpg".format(stem, k))
            if not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = out + ".tmp"
                im.crop((x1, y1, x2, y2)).save(tmp, format="JPEG", quality=quality)
                os.replace(tmp, out)
            rows.append({
                "path": os.path.abspath(out).replace("\\", "/"), "stem": stem, "species": sp,
                "VidKey": m["VidKey"], "siteID": m["siteID"], "card": m["card"],
                "date": m["date"], "time": m["time"], "videoID": m["videoID"],
                "frameID": m["frameID"], "camera_type": m["camera_type"],
                "within_BBNC": int(m["within_BBNC"]), "crop_index": k,
                "n_boxes_in_frame": len(boxes), "img_w": W, "img_h": H,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "crop_w": x2 - x1, "crop_h": y2 - y1, "clipped": clipped})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "classify", "config_classify.yaml"))
    ap.add_argument("--check-only", action="store_true", help="run the checks, write nothing")
    ap.add_argument("--species", nargs="+", help="only these species folders (for testing)")
    ap.add_argument("--out", help="write crops here instead of <YOLO_ROOT>/<YOLO_CROPS_DIR>")
    args = ap.parse_args()

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    root = conf["YOLO_ROOT"]
    ann_dir = os.path.join(root, conf["YOLO_ANN_DIR"])
    out_root = args.out or os.path.join(root, conf["YOLO_CROPS_DIR"])

    classes = read_classes(os.path.join(root, conf["YOLO_CLASSES"]))
    if "animal" not in classes:
        sys.exit("No 'animal' class in {}".format(conf["YOLO_CLASSES"]))
    animal_id = classes.index("animal")

    print("Reading metadata ...", flush=True)
    meta = load_metadata(os.path.join(root, conf["YOLO_METADATA"]))
    print("Checking images and labels in {} ...".format(ann_dir), flush=True)
    frames, problems, counts = scan(ann_dir, meta, animal_id, args.species)

    print("\nFrames to crop: {frames}  boxes: {boxes}".format(**counts))
    for k in ("skipped_zero_size_box", "skipped_non_animal_box", "frames_without_usable_box",
              "ignored_files"):
        if counts[k]:
            print("  {}: {}".format(k, counts[k]))
    fatal = {k: v for k, v in problems.items() if v and k in FATAL}
    for k, v in fatal.items():
        print("PROBLEM {}: {} (e.g. {})".format(k, len(v), "; ".join(v[:5])))
    if fatal:
        sys.exit("\nStopped before cropping: fix the problems above, then run again.")
    print("All checks passed.")
    if args.check_only:
        return

    print("\nCropping into {} ...".format(out_root), flush=True)
    os.makedirs(out_root, exist_ok=True)
    work = lambda item: crop_frame(item, meta, out_root, int(conf.get("YOLO_JPEG_QUALITY", 95)))
    rows = []
    with ThreadPoolExecutor(max_workers=int(conf.get("YOLO_WORKERS", 8))) as pool:
        results = pool.map(work, frames)
        if tqdm:
            results = tqdm(results, total=len(frames), unit="frame")
        for r in results:
            rows += r

    index = pd.DataFrame(rows).sort_values(["species", "VidKey", "stem", "crop_index"])
    index["small"] = (index[["crop_w", "crop_h"]].min(axis=1) < SMALL_PX)
    tmp = os.path.join(out_root, "crops_index.csv.tmp")
    index.to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(out_root, "crops_index.csv"))
    summary = index.groupby("species").agg(
        frames=("stem", "nunique"), videos=("VidKey", "nunique"), sites=("siteID", "nunique"),
        crops=("path", "size"), small_crops=("small", "sum"), clipped=("clipped", "sum"),
        crops_within_BBNC=("within_BBNC", "sum")).reset_index()
    summary.to_csv(os.path.join(out_root, "crops_summary.csv"), index=False)

    print("\nDone: {} crops from {} frames, {} videos, {} sites.".format(
        len(index), index["stem"].nunique(), index["VidKey"].nunique(), index["siteID"].nunique()))
    print("  under {} px on a side: {}   clipped at the image edge: {}   within BBNC: {}".format(
        SMALL_PX, int(index["small"].sum()), int(index["clipped"].sum()),
        int(index["within_BBNC"].sum())))
    print("Index: {}".format(os.path.join(out_root, "crops_index.csv")))


if __name__ == "__main__":
    main()
