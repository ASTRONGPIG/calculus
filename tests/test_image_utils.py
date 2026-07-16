import tempfile
import unittest
from pathlib import Path

from src.common import collect_images, natural_sort_key


class ImageUtilsTests(unittest.TestCase):
    def test_natural_sort_key_orders_numbered_images(self):
        names = ["image10.png", "image2.png", "image1.png"]

        self.assertEqual(
            sorted(names, key=natural_sort_key),
            ["image1.png", "image2.png", "image10.png"],
        )

    def test_collect_images_filters_and_sorts_supported_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["image10.png", "note.txt", "image2.jpg", "image1.webp"]:
                (root / name).touch()

            self.assertEqual(
                [path.name for path in collect_images(root)],
                ["image1.webp", "image2.jpg", "image10.png"],
            )


if __name__ == "__main__":
    unittest.main()
