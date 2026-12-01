#!/usr/bin/env python3
"""Download Makerere beans and convert each split to chat.json + images.zip."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


REPO = "AI-Lab-Makerere/beans"
SPLITS = {"train": 1034, "validation": 133, "test": 128}
LABELS = {
    "angular_leaf_spot": "角斑病",
    "bean_rust": "豆锈病",
    "healthy": "健康",
}
QUESTION = "<image>\n这张豆叶的状态属于哪一类？只回答：健康、豆锈病或角斑病。"


def find_source(source_dir: Path, split: str, download: bool) -> Path:
    candidates = [source_dir / "data" / f"{split}.zip", source_dir / f"{split}.zip"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if not download:
        raise FileNotFoundError(f"缺少 {split}.zip；检查 --source-dir {source_dir}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("先执行：python -m pip install 'huggingface_hub>=0.25,<1'") from exc
    print(f"下载 {REPO}/data/{split}.zip ...", flush=True)
    return Path(hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=f"data/{split}.zip",
        local_dir=str(source_dir),
    ))


def class_of_member(member: str) -> str | None:
    name = Path(member.replace("\\", "/")).name.lower()
    if Path(name).suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        return None
    parts = [p.lower() for p in member.replace("\\", "/").split("/")]
    matches = [label for label in LABELS if label in parts or name.startswith(label + "_")]
    if len(matches) != 1:
        raise ValueError(f"无法唯一确定图片类别：{member}")
    return matches[0]


def convert_split(source_zip: Path, target: Path, split: str, expected: int | None,
                  seen_hashes: set[str]) -> Counter:
    target.mkdir(parents=True, exist_ok=True)
    records = []
    counts = Counter()
    with ZipFile(source_zip) as src, ZipFile(target / "images.zip", "w", ZIP_STORED) as dst:
        members = sorted(m for m in src.namelist() if not m.endswith("/"))
        for member in members:
            label = class_of_member(member)
            if label is None:
                continue
            raw = src.read(member)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen_hashes:
                raise ValueError(f"跨划分或划分内存在重复图片：{member}")
            seen_hashes.add(digest)
            suffix = Path(member).suffix.lower()
            image_name = f"{split}_{len(records):06d}{suffix}"
            dst.writestr(image_name, raw)
            records.append({
                "id": f"beans_{split}_{len(records):06d}",
                "image": image_name,
                "conversations": [
                    {"from": "human", "value": QUESTION},
                    {"from": "gpt", "value": LABELS[label]},
                ],
            })
            counts[label] += 1
    if expected is not None and len(records) != expected:
        raise ValueError(f"{split} 实际 {len(records)} 张，预期 {expected} 张；请检查源 ZIP")
    if set(counts) != set(LABELS):
        raise ValueError(f"{split} 类别不全：{dict(counts)}")
    (target / "chat.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with ZipFile(target / "images.zip") as check:
        images = set(check.namelist())
    if images != {record["image"] for record in records}:
        raise ValueError(f"{split} 中 JSON 和图片 ZIP 不对应")
    print(f"{split}: {len(records)} 张；{dict(counts)}；保存到 {target}", flush=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/beans_source"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/beans_llava"))
    parser.add_argument("--no-download", action="store_true", help="只使用已下载的原始 ZIP")
    args = parser.parse_args()
    seen_hashes: set[str] = set()
    for split, expected in SPLITS.items():
        source = find_source(args.source_dir, split, not args.no_download)
        convert_split(source, args.output_dir / split, split, expected, seen_hashes)
    metadata = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "license": "MIT (as listed in the Hugging Face dataset card)",
        "classes": LABELS,
        "splits": SPLITS,
        "format": "chat.json + images.zip",
    }
    (args.output_dir / "source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("完成。仅用 train 训练；validation/test 留作效果比较。", flush=True)


if __name__ == "__main__":
    main()
