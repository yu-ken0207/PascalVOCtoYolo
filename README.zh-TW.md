# Pascal VOC 轉 YOLO

[English](README.md) | **繁體中文**

[![Tests](https://github.com/yu-ken0207/PascalVOCtoYolo/actions/workflows/test.yml/badge.svg)](https://github.com/yu-ken0207/PascalVOCtoYolo/actions/workflows/test.yml)

一個指令就把一個資料夾的 Pascal VOC XML 標註整理成 YOLO 可以直接訓練的資料集：每張圖一個標籤檔、切好訓練和驗證集、產生 `data.yaml`。只用到 Python 標準函式庫。

![一張有貓和狗的照片、它的 Pascal VOC 標註數值，以及 voc2yolo.py 轉出來的 YOLO 標籤](docs/example.jpg)

<sub>照片上的框是用轉出來的 YOLO 數字畫回去的。照片：[blende12](https://commons.wikimedia.org/wiki/File:Animals-gfce1d0472_1280.jpg)，CC0。</sub>

## 使用

圖片和 XML 放在同一個資料夾（像下面的 Kaggle 資料集）：

```bash
python voc2yolo.py yolo-animal-detection-small/train --classes cat,monkey,dog
```

Pascal VOC 原本的結構，圖片在 `JPEGImages/`：

```bash
python voc2yolo.py VOC2012/Annotations --images VOC2012/JPEGImages --out VOC2012/yolo
```

接著就能訓練，例如用 Ultralytics：

```bash
yolo train data=VOC2012/yolo/data.yaml model=yolo11n.pt
```

| 參數 | 預設 | |
|---|---|---|
| `annotations` | （必填） | 放 `.xml` 的資料夾 |
| `--images` | 跟標註同一個資料夾 | 放圖片的資料夾（`.jpg`、`.jpeg`、`.png`、`.bmp`，用檔名對應 XML） |
| `--classes` | XML 裡出現的所有類別，照字母排 | 類別名稱，照順序用逗號分開；不在清單裡的物件會略過 |
| `--val` | `0.2` | 驗證集占幾成 |
| `--seed` | `0` | 亂數種子，同樣的指令切出一樣的結果 |
| `--skip-difficult` | | 略過標成 `difficult` 的物件 |
| `--out` | 圖片的資料夾 | `classes.txt`、`train.txt`、`val.txt`、`data.yaml` 放哪裡 |

## 產生什麼

每張圖一個標籤檔，放在 YOLO 會去找的地方：圖片旁邊；圖片如果在 `images/` 資料夾裡，就放進對應的 `labels/` 資料夾。每個框一行：類別編號，接著框中心的 x、y、寬、高，都換算成占圖片寬高的比例。

一張 100 × 200 的圖，猴子從 (11, 21) 到 (51, 81)，用 `--classes cat,monkey,dog`：

```xml
<annotation>
  <size><width>100</width><height>200</height><depth>3</depth></size>
  <object>
    <name>monkey</name>
    <bndbox><xmin>11</xmin><ymin>21</ymin><xmax>51</xmax><ymax>81</ymax></bndbox>
  </object>
</annotation>
```

會變成

```text
1 0.300000 0.250000 0.400000 0.300000
```

中心點往回移一個像素，是因為 VOC 的像素從 1 開始算，跟 Ultralytics 自己轉 VOC 的做法一樣。

清單旁邊的 `data.yaml` 指向這些清單：

```yaml
train: "/data/VOC2012/yolo/train.txt"
val: "/data/VOC2012/yolo/val.txt"
nc: 3
names: ["cat", "monkey", "dog"]
```

XML 裡沒寫圖片大小、或找不到對應圖片的，會略過並在輸出列出檔名。一張圖的物件全部被略過時，標籤檔是空的，YOLO 會把它當成背景圖。

## 測試

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

## 使用的資料集

Kaggle 上的 [Monkey, Cat and Dog detection](https://www.kaggle.com/datasets/tarunbisht11/yolo-animal-detection-small)（類別：cat、monkey、dog）。

## 授權

Apache-2.0，見 [LICENSE](LICENSE)。
