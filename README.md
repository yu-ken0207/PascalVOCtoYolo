# Pascal VOC to YOLO

**English** | [繁體中文](README.zh-TW.md)

[![Tests](https://github.com/yu-ken0207/PascalVOCtoYolo/actions/workflows/test.yml/badge.svg)](https://github.com/yu-ken0207/PascalVOCtoYolo/actions/workflows/test.yml)

Turns a folder of Pascal VOC XML annotations into a dataset YOLO can train on, in one command: a label file per image, a train/val split, and `data.yaml`. Only the Python standard library is used.

![A photo with a cat box and a dog box, the Pascal VOC values, and the YOLO lines voc2yolo.py wrote for them](docs/example.jpg)

<sub>The boxes on the photo are drawn back from the YOLO lines. Photo: [blende12](https://commons.wikimedia.org/wiki/File:Animals-gfce1d0472_1280.jpg), CC0.</sub>

## Usage

Images and XML files in one folder (as in the Kaggle dataset below):

```bash
python voc2yolo.py yolo-animal-detection-small/train --classes cat,monkey,dog
```

The Pascal VOC layout, with images in `JPEGImages/`:

```bash
python voc2yolo.py VOC2012/Annotations --images VOC2012/JPEGImages --out VOC2012/yolo
```

Then train, for example with Ultralytics:

```bash
yolo train data=VOC2012/yolo/data.yaml model=yolo11n.pt
```

| Option | Default | |
|---|---|---|
| `annotations` | (required) | folder with the `.xml` files |
| `--images` | the annotations folder | folder with the images (`.jpg`, `.jpeg`, `.png`, `.bmp`, matched to the XML by file name) |
| `--classes` | every name in the XML files, sorted | class names in order, comma-separated; objects of other classes are left out |
| `--val` | `0.2` | share of images for validation |
| `--seed` | `0` | random seed, so the same command gives the same split |
| `--skip-difficult` | | leave out objects marked `difficult` |
| `--out` | the images folder | where `classes.txt`, `train.txt`, `val.txt` and `data.yaml` go |

## What it writes

For each image, a label file where YOLO looks for it: beside the image, or in a `labels/` folder if the image is in an `images/` folder. One line per box: the class number, then the box center x and y, width and height, as fractions of the image size.

A 100 × 200 image with a monkey from (11, 21) to (51, 81), with `--classes cat,monkey,dog`:

```xml
<annotation>
  <size><width>100</width><height>200</height><depth>3</depth></size>
  <object>
    <name>monkey</name>
    <bndbox><xmin>11</xmin><ymin>21</ymin><xmax>51</xmax><ymax>81</ymax></bndbox>
  </object>
</annotation>
```

becomes

```text
1 0.300000 0.250000 0.400000 0.300000
```

The center is shifted by one pixel because VOC counts pixels from 1, the same as Ultralytics' own VOC conversion.

Next to the lists, `data.yaml` points at them:

```yaml
train: "/data/VOC2012/yolo/train.txt"
val: "/data/VOC2012/yolo/val.txt"
nc: 3
names: ["cat", "monkey", "dog"]
```

An XML file without an image size, or without a matching image, is skipped and named in the output. An image whose objects are all left out gets an empty label file, which YOLO treats as background.

## Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

## Dataset used

[Monkey, Cat and Dog detection](https://www.kaggle.com/datasets/tarunbisht11/yolo-animal-detection-small) on Kaggle (classes: cat, monkey, dog).

## License

Apache-2.0, see [LICENSE](LICENSE).
