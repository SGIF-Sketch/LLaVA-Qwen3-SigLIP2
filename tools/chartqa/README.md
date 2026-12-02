# ChartQA English chart question answering data pack

Source: [HuggingFaceM4/ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA), whose dataset card lists GPL-3.0. The source has 28,299 training questions, 1,920 validation questions, and 2,500 test questions. This pack is a converter only; source images are downloaded on your server.

The project default converts the first 5,000 training questions, plus all validation and test questions. It downloads the first training Parquet shard and the validation/test shards (roughly 338 MB total). Outputs may use considerably more disk space. The original image remains unmodified, and repeated questions about the same image share one ZIP entry within a split.

## Server commands

Upload `chartqa_llava_bundle.zip` to `/root/llava`, then run:

```bash
cd /root/llava
mkdir -p tools/chartqa
python -m zipfile -e chartqa_llava_bundle.zip tools/chartqa
python -m pip install 'huggingface_hub>=0.25,<1' 'pyarrow>=15' 'Pillow>=10'
python tools/chartqa/prepare_chartqa.py
```

Output:

```text
data/chartqa_llava/
  train/chat.json        train/images.zip        train/references.jsonl
  validation/chat.json   validation/images.zip   validation/references.jsonl
  test/chat.json         test/images.zip         test/references.jsonl
  source.json
```

Use the same training entry point as your existing CC3M-style project:

```bash
python train_q3.py --data data/chartqa_llava/train --output output/chartqa_lora
```

`chat.json` uses the existing `id`, `image`, and `conversations` fields. The English question begins with `<image>`, and the answer is the first official reference answer. `references.jsonl` keeps every official answer for future evaluation or reward functions. Keep validation and test out of training.

Chart text can be small; a 384-pixel vision encoder may struggle to read it. The first shard is a project-sized training subset, not the complete ChartQA training set. For a full-data run, this converter must be extended to iterate all three training shards.
