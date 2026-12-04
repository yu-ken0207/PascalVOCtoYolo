import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from voc2yolo import convert_box, label_path, main


def voc_xml(objects, width=100, height=200):
    size = f"<size><width>{width}</width><height>{height}</height><depth>3</depth></size>" if width else ""
    objs = "".join(
        f"<object><name>{name}</name><difficult>{int(difficult)}</difficult>"
        f"<bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin><xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>"
        for name, b, difficult in objects
    )
    return f"<annotation><filename>x.jpg</filename>{size}{objs}</annotation>"


def make(folder, stem, objects, ext=".jpg", images=None, **size):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.xml").write_text(voc_xml(objects, **size))
    (images or folder).mkdir(parents=True, exist_ok=True)
    (images or folder).joinpath(f"{stem}{ext}").write_bytes(b"")


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class ConvertBoxTest(unittest.TestCase):
    def test_center_and_size(self):
        # x = (11 + 51) / 2 - 1 = 30 of 100; y = (21 + 81) / 2 - 1 = 50 of 200
        self.assertEqual(convert_box(100, 200, 11, 21, 51, 81), (0.30, 0.25, 0.40, 0.30))

    def test_box_at_the_edge_stays_in_range(self):
        x, y, w, h = convert_box(100, 100, 0, 0, 1, 1)
        self.assertEqual((x, y), (0.0, 0.0))
        self.assertEqual((w, h), (0.01, 0.01))


class LabelPathTest(unittest.TestCase):
    def test_beside_the_image(self):
        self.assertEqual(label_path(Path("/d/JPEGImages/a.jpg")), Path("/d/JPEGImages/a.txt"))

    def test_images_folder_maps_to_labels(self):
        self.assertEqual(label_path(Path("/d/images/train/a.png")), Path("/d/labels/train/a.txt"))


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_folder_with_classes_found_in_the_xml(self):
        d = self.root / "animals"
        make(d, "a", [("monkey", (11, 21, 51, 81), False), ("cat", (1, 1, 11, 21), False)])
        make(d, "b", [("dog", (11, 21, 51, 81), False)], ext=".png")
        code, out, err = run([d])
        self.assertEqual(code, 0)
        self.assertEqual((d / "classes.txt").read_text(), "cat\ndog\nmonkey\n")
        self.assertEqual((d / "a.txt").read_text(),
                         "2 0.300000 0.250000 0.400000 0.300000\n0 0.050000 0.050000 0.100000 0.100000\n")
        self.assertEqual((d / "b.txt").read_text(), "1 0.300000 0.250000 0.400000 0.300000\n")
        self.assertEqual(len((d / "train.txt").read_text().splitlines()), 1)
        self.assertEqual(len((d / "val.txt").read_text().splitlines()), 1)
        self.assertEqual((d / "data.yaml").read_text(),
                         f'train: "{d / "train.txt"}"\nval: "{d / "val.txt"}"\nnc: 3\nnames: ["cat", "dog", "monkey"]\n')
        self.assertIn("2 of 2 XML files converted, 3 boxes", out)

    def test_given_classes_keep_their_order_and_others_are_left_out(self):
        d = self.root / "animals"
        make(d, "a", [("monkey", (11, 21, 51, 81), False), ("bird", (1, 1, 11, 21), False)])
        code, out, err = run([d, "--classes", "cat,monkey,dog", "--val", "0"])
        self.assertEqual((d / "a.txt").read_text(), "1 0.300000 0.250000 0.400000 0.300000\n")
        self.assertIn("left out 1: class not listed: bird", out)
        self.assertEqual((d / "val.txt").read_text(), "")

    def test_skip_difficult(self):
        d = self.root / "animals"
        make(d, "a", [("cat", (11, 21, 51, 81), True), ("cat", (1, 1, 11, 21), False)])
        run([d, "--skip-difficult"])
        self.assertEqual((d / "a.txt").read_text(), "0 0.050000 0.050000 0.100000 0.100000\n")

    def test_voc_layout_writes_labels_beside_the_images_and_lists_to_out(self):
        voc = self.root / "VOC2012"
        make(voc / "Annotations", "2008_000001", [("cat", (11, 21, 51, 81), False)], images=voc / "JPEGImages")
        code, out, err = run([voc / "Annotations", "--images", voc / "JPEGImages", "--out", voc / "yolo"])
        self.assertEqual(code, 0)
        self.assertTrue((voc / "JPEGImages" / "2008_000001.txt").exists())
        self.assertTrue((voc / "yolo" / "data.yaml").exists())

    def test_images_folder_gets_a_labels_folder(self):
        data = self.root / "data"
        make(data / "annotations", "a", [("cat", (11, 21, 51, 81), False)], images=data / "images")
        run([data / "annotations", "--images", data / "images"])
        self.assertTrue((data / "labels" / "a.txt").exists())

    def test_split_is_the_same_with_the_same_seed(self):
        d = self.root / "animals"
        for i in range(10):
            make(d, f"img{i}", [("cat", (11, 21, 51, 81), False)])
        run([d, "--seed", "7"])
        first = (d / "val.txt").read_text()
        run([d, "--seed", "7"])
        self.assertEqual((d / "val.txt").read_text(), first)
        self.assertEqual(len(first.splitlines()), 2)

    def test_skips_xml_without_image_or_size(self):
        d = self.root / "animals"
        make(d, "ok", [("cat", (11, 21, 51, 81), False)])
        make(d, "nosize", [("cat", (11, 21, 51, 81), False)], width=0)
        (d / "orphan.xml").write_text(voc_xml([("cat", (11, 21, 51, 81), False)]))
        code, out, err = run([d])
        self.assertIn("skipped nosize.xml: no image size in the XML", err)
        self.assertIn("skipped orphan.xml: no image named orphan", err)
        self.assertIn("1 of 3 XML files converted", out)

    def test_folder_without_xml_is_an_error(self):
        with self.assertRaises(SystemExit) as stop:
            run([self.root])
        self.assertIn("no .xml files", str(stop.exception.code))


if __name__ == "__main__":
    unittest.main()
