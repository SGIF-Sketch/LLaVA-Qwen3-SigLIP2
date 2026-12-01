import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from prepare_beans import LABELS, convert_split


class ConversionTest(unittest.TestCase):
    def test_split_outputs_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "train.zip"
            with ZipFile(source, "w") as archive:
                for index, label in enumerate(LABELS):
                    image = Image.new("RGB", (4, 4), (index * 80, 10, 20))
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG")
                    archive.writestr(f"train/{label}/{label}_train.{index}.jpg", buffer.getvalue())
            counts = convert_split(source, root / "output", "train", 3, set())
            self.assertEqual(set(counts), set(LABELS))
            records = json.loads((root / "output" / "chat.json").read_text(encoding="utf-8"))
            with ZipFile(root / "output" / "images.zip") as images:
                self.assertEqual({r["image"] for r in records}, set(images.namelist()))
            self.assertEqual({r["conversations"][1]["value"] for r in records}, set(LABELS.values()))


if __name__ == "__main__":
    unittest.main()
