"""Check strict generated-image condition accounting."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluate_nicopp_generated import find_generated


class GeneratedLayoutTest(unittest.TestCase):
    def test_flat_held_out_counts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("00_0000.png", "00_0001.png", "01_0000.png", "01_0001.png"):
                (root / name).touch()
            expected = [(0, "grass"), (1, "grass"), (0, "grass"), (1, "grass")]
            paths, counts = find_generated(root, expected, ["kangaroo", "dolphin"])
            self.assertEqual(len(paths), 4)
            self.assertEqual(counts, {(0, "grass"): 2, (1, "grass"): 2})

    def test_nested_scene_class_counts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for scene, name in (("outdoor", "kangaroo"), ("water", "dolphin")):
                directory = root / scene / name
                directory.mkdir(parents=True)
                for index in range(2):
                    (directory / f"{index:03d}.png").touch()
            expected = [(0, "outdoor"), (1, "water")] * 2
            paths, counts = find_generated(root, expected, ["kangaroo", "dolphin"])
            self.assertEqual(len(paths), 4)
            self.assertEqual(counts, {(0, "outdoor"): 2, (1, "water"): 2})
            (root / "water" / "dolphin" / "002.png").touch()
            with self.assertRaisesRegex(ValueError, "counts differ"):
                find_generated(root, expected, ["kangaroo", "dolphin"])


if __name__ == "__main__":
    unittest.main()
