"""Turn a folder of Pascal VOC XML annotations into a YOLO dataset: labels, train/val lists and data.yaml."""
import argparse
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")


def convert_box(width, height, xmin, ymin, xmax, ymax):
    """VOC corners (1-based pixels) to YOLO center and size, normalized to 0-1.

    The -1 follows Ultralytics' own VOC conversion, which treats VOC pixels as 1-based.
    """
    x = ((xmin + xmax) / 2 - 1) / width
    y = ((ymin + ymax) / 2 - 1) / height
    w = (xmax - xmin) / width
    h = (ymax - ymin) / height
    return tuple(min(max(v, 0.0), 1.0) for v in (x, y, w, h))


def read_xml(path):
    """Return (width, height, [(name, difficult, (xmin, ymin, xmax, ymax)), ...]); width is 0 if size is missing."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0
    objects = []
    for obj in root.iter("object"):
        box = obj.find("bndbox")
        corners = tuple(float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        difficult = obj.findtext("difficult", "0").strip() == "1"
        objects.append((obj.findtext("name").strip(), difficult, corners))
    return width, height, objects


def find_image(images_dir, stem):
    for ext in IMAGE_TYPES:
        for candidate in (images_dir / f"{stem}{ext}", images_dir / f"{stem}{ext.upper()}"):
            if candidate.exists():
                return candidate
    return None


def label_path(image):
    """Where YOLO looks for an image's labels: beside it, or in labels/ if the image is under images/."""
    parts = image.parts
    if "images" in parts[:-1]:
        i = len(parts) - 2 - parts[:-1][::-1].index("images")
        return Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
    return image.with_suffix(".txt")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotations", type=Path, help="folder with the Pascal VOC .xml files")
    p.add_argument("--images", type=Path,
                   help="folder with the images, if not the same as the annotations (for example VOC's JPEGImages)")
    p.add_argument("--classes",
                   help="class names in order, comma-separated, for example cat,monkey,dog; "
                        "default: every name in the XML files, sorted")
    p.add_argument("--val", type=float, default=0.2, help="share of images for validation (default: 0.2)")
    p.add_argument("--seed", type=int, default=0, help="random seed for the train/val split (default: 0)")
    p.add_argument("--skip-difficult", action="store_true", help="leave out objects marked difficult")
    p.add_argument("--out", type=Path,
                   help="folder for classes.txt, train.txt, val.txt and data.yaml (default: the images folder)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    annotations = args.annotations.resolve()
    images_dir = (args.images or args.annotations).resolve()
    out = (args.out or images_dir).resolve()
    if not 0 <= args.val < 1:
        sys.exit("error: --val must be at least 0 and less than 1")

    xml_files = sorted(annotations.glob("*.xml"))
    if not xml_files:
        sys.exit(f"error: no .xml files in {annotations}")

    parsed = {}
    for xml in xml_files:
        width, height, objects = read_xml(xml)
        if width <= 0 or height <= 0:
            print(f"skipped {xml.name}: no image size in the XML", file=sys.stderr)
            continue
        image = find_image(images_dir, xml.stem)
        if image is None:
            print(f"skipped {xml.name}: no image named {xml.stem} in {images_dir}", file=sys.stderr)
            continue
        parsed[image] = (width, height, objects)

    if args.classes:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    else:
        classes = sorted({name for _, _, objects in parsed.values() for name, _, _ in objects})
    index = {name: i for i, name in enumerate(classes)}

    boxes, left_out = 0, Counter()
    for image, (width, height, objects) in parsed.items():
        lines = []
        for name, difficult, corners in objects:
            if name not in index:
                left_out[f"class not listed: {name}"] += 1
            elif difficult and args.skip_difficult:
                left_out["difficult"] += 1
            else:
                lines.append(f"{index[name]} " + " ".join(f"{v:.6f}" for v in convert_box(width, height, *corners)))
        label = label_path(image)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("".join(f"{line}\n" for line in lines))
        boxes += len(lines)

    images = sorted(parsed)
    random.Random(args.seed).shuffle(images)
    n_val = round(len(images) * args.val)
    if args.val > 0 and len(images) >= 2:
        n_val = min(max(n_val, 1), len(images) - 1)
    val, train = images[:n_val], images[n_val:]

    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("".join(f"{c}\n" for c in classes))
    (out / "train.txt").write_text("".join(f"{p}\n" for p in train))
    (out / "val.txt").write_text("".join(f"{p}\n" for p in val))
    (out / "data.yaml").write_text(
        f"train: {json.dumps(str(out / 'train.txt'))}\n"
        f"val: {json.dumps(str(out / 'val.txt'))}\n"
        f"nc: {len(classes)}\n"
        f"names: [{', '.join(json.dumps(c, ensure_ascii=False) for c in classes)}]\n"
    )

    print(f"{len(classes)} classes: {', '.join(classes)}")
    print(f"{len(parsed)} of {len(xml_files)} XML files converted, {boxes} boxes")
    for reason, count in sorted(left_out.items()):
        print(f"  left out {count}: {reason}")
    print(f"train {len(train)}, val {len(val)}; wrote classes.txt, train.txt, val.txt, data.yaml to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
