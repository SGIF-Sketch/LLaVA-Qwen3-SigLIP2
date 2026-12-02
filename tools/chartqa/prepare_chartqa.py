#!/usr/bin/env python3
"""Convert ChartQA Parquet shards into LLaVA chat.json + images.zip splits."""

import argparse
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


REPO = "HuggingFaceM4/ChartQA"
PREFIX = {"train": "train", "validation": "val", "test": "test"}


def source_file(source_dir: Path, split: str, download: bool) -> Path:
    prefix = PREFIX[split]
    matches = sorted((source_dir / "data").glob(f"{prefix}-*.parquet"))
    if matches:
        return matches[0]
    if not download:
        raise FileNotFoundError(f"No {prefix}-*.parquet in {source_dir / 'data'}")
    from huggingface_hub import HfApi, hf_hub_download

    names = sorted(n for n in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if n.startswith(f"data/{prefix}-") and n.endswith(".parquet"))
    if not names:
        raise FileNotFoundError(f"No {prefix} Parquet shard found in {REPO}")
    name = names[0]  # One train shard is enough for the 5,000-row project version.
    print(f"Downloading {REPO}/{name} ...", flush=True)
    return Path(hf_hub_download(repo_id=REPO, repo_type="dataset", filename=name,
                                local_dir=str(source_dir)))


def image_bytes(image: dict) -> tuple[bytes, str]:
    raw = image.get("bytes") if isinstance(image, dict) else None
    if not raw:
        raise ValueError("Parquet image has no embedded bytes")
    from PIL import Image

    with Image.open(BytesIO(raw)) as picture:
        picture.verify()
        fmt = picture.format
    suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(fmt)
    if suffix is None:
        raise ValueError(f"Unsupported image format: {fmt}")
    return raw, suffix


def convert_split(parquet_path: Path, target: Path, split: str, limit: int) -> dict:
    import pyarrow.parquet as pq

    target.mkdir(parents=True, exist_ok=True)
    rows = []
    references = []
    image_names = {}
    source_counts = Counter()
    parquet = pq.ParquetFile(parquet_path)
    required = {"image", "query", "label", "human_or_machine"}
    missing = required - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing Parquet columns: {sorted(missing)}")
    with ZipFile(target / "images.zip", "w", ZIP_STORED) as archive:
        for batch in parquet.iter_batches(batch_size=32, columns=sorted(required)):
            for item in batch.to_pylist():
                if len(rows) >= limit:
                    break
                question = str(item["query"] or "").strip()
                answers = [str(x).strip() for x in (item["label"] or []) if str(x).strip()]
                if not question or not answers:
                    raise ValueError(f"Empty question or answer in {parquet_path}")
                raw, suffix = image_bytes(item["image"])
                digest = hashlib.sha256(raw).hexdigest()
                image_name = image_names.get(digest)
                if image_name is None:
                    image_name = f"{split}_{digest[:20]}{suffix}"
                    archive.writestr(image_name, raw)
                    image_names[digest] = image_name
                row_id = f"chartqa_{split}_{len(rows):06d}"
                rows.append({
                    "id": row_id,
                    "image": image_name,
                    "conversations": [
                        {"from": "human", "value": "<image>\n" + question},
                        {"from": "gpt", "value": answers[0]},
                    ],
                })
                references.append({"id": row_id, "answers": answers})
                source_counts[str(item["human_or_machine"])] += 1
            if len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No rows converted from {parquet_path}")
    (target / "chat.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    (target / "references.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in references),
        encoding="utf-8")
    with ZipFile(target / "images.zip") as archive:
        names = set(archive.namelist())
    if names != {r["image"] for r in rows}:
        raise ValueError(f"Image references do not match ZIP in {split}")
    print(f"{split}: {len(rows)} QA pairs, {len(names)} unique images -> {target}", flush=True)
    return {"qa_pairs": len(rows), "unique_images": len(names), "source_type_counts": dict(source_counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/chartqa_source"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/chartqa_llava"))
    parser.add_argument("--train-limit", type=int, default=5000)
    parser.add_argument("--validation-limit", type=int, default=1920)
    parser.add_argument("--test-limit", type=int, default=2500)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    limits = {"train": args.train_limit, "validation": args.validation_limit,
              "test": args.test_limit}
    if any(v <= 0 for v in limits.values()):
        parser.error("All limits must be positive")
    summary = {}
    for split in PREFIX:
        source = source_file(args.source_dir, split, not args.no_download)
        summary[split] = convert_split(source, args.output_dir / split, split, limits[split])
    info = {"source": f"https://huggingface.co/datasets/{REPO}",
            "license": "GPL-3.0 (dataset card)", "limits": limits, "actual": summary,
            "format": "chat.json + images.zip; references.jsonl for all gold answers"}
    (args.output_dir / "source.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Done. Train on train only; keep validation and test separate.", flush=True)


if __name__ == "__main__":
    main()
