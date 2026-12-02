import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from prepare_chartqa import convert_split


class ChartQAConversionTest(unittest.TestCase):
    def test_parquet_to_chat_and_deduplicated_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            picture = Image.new("RGB", (8, 8), "blue")
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            rows = [
                {"image": {"bytes": buffer.getvalue(), "path": None},
                 "query": "What is the highest value?", "label": ["42", "42.0"],
                 "human_or_machine": 0},
                {"image": {"bytes": buffer.getvalue(), "path": None},
                 "query": "Is it above 40?", "label": ["Yes"],
                 "human_or_machine": 1},
            ]
            source = root / "train-00000-of-00003-example.parquet"
            pq.write_table(pa.Table.from_pylist(rows), source)
            summary = convert_split(source, root / "out", "train", 2)
            self.assertEqual(summary["qa_pairs"], 2)
            self.assertEqual(summary["unique_images"], 1)
            chat = json.loads((root / "out" / "chat.json").read_text(encoding="utf-8"))
            self.assertEqual(chat[0]["conversations"][1]["value"], "42")
            self.assertEqual(chat[0]["image"], chat[1]["image"])
            with ZipFile(root / "out" / "images.zip") as archive:
                self.assertEqual(len(archive.namelist()), 1)
                self.assertEqual(archive.testzip(), None)
            refs = [json.loads(x) for x in (root / "out" / "references.jsonl").read_text().splitlines()]
            self.assertEqual(refs[0]["answers"], ["42", "42.0"])


if __name__ == "__main__":
    unittest.main()
