import json
from pathlib import Path

import torch
from PIL import Image

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


# ==============================
# 1. Dataset：读取原始数据
# ==============================

class LlavaDataset(Dataset):

    def __init__(self, directory):

        self.root = Path(directory)

        # 读取JSON文件
        self.rows = json.loads(
            (self.root / "chat.json").read_text(
                encoding="utf-8"
            )
        )

        # 建立图片路径索引
        # 兼容解压后存在多层目录的情况
        self.image_map = {}

        for path in (self.root / "images_dl").rglob("*"):

            if path.is_file() and path.suffix.lower() in (
                ".jpg", ".jpeg", ".png"
            ):

                self.image_map[path.name] = path

        # 过滤没有对应图片的数据
        self.rows = [
            row for row in self.rows
            if Path(row["image"]).name in self.image_map
        ]

        print("有效数据数量:", len(self.rows))


    def __len__(self):

        return len(self.rows)


    def __getitem__(self, index):

        row = self.rows[index]

        question = row["conversations"][0]["value"]

        answer = row["conversations"][1]["value"]

        image_path = self.image_map[
            Path(row["image"]).name
        ]

        return question, answer, image_path


# ==============================
# 2. 处理单条数据
# ==============================

def convert_one_piece(
    question,
    answer,
    image_path,
    processor,
):

    tokenizer = processor.tokenizer

    # 读取图片
    with Image.open(image_path) as source:

        image = source.convert("RGB")

    # 构造Qwen3对话模板
    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": question,
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

    # 同时处理图片和问题
    prepared = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    )

    question_ids = prepared["input_ids"]

    # 对答案进行Token化
    answer_ids = tokenizer(
        answer,
        add_special_tokens=False,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )["input_ids"]

    # 结束符
    eos = torch.tensor(
        [[tokenizer.eos_token_id]],
        dtype=torch.long,
    )

    # 拼接问题、答案、EOS
    input_ids = torch.cat(
        [
            question_ids,
            answer_ids,
            eos,
        ],
        dim=1,
    )

    # 构造Labels
    labels = torch.cat(
        [
            torch.full_like(
                question_ids,
                -100,
            ),
            answer_ids,
            eos,
        ],
        dim=1,
    )

    attention_mask = torch.ones_like(
        input_ids
    )

    pixel_values = prepared[
        "pixel_values"
    ]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
    }


# ==============================
# 3. Collator：组织一个Batch
# ==============================

class LlavaCollator:

    def __init__(self, processor):

        self.processor = processor

        self.pad_id = (
            processor.tokenizer.pad_token_id
        )


    def __call__(self, batch):

        batch_input_ids = []

        batch_labels = []

        batch_attention_mask = []

        batch_pixel_values = []

        # 逐条处理Batch中的样本
        for question, answer, image_path in batch:

            result = convert_one_piece(
                question,
                answer,
                image_path,
                self.processor,
            )

            batch_input_ids.append(
                result["input_ids"].squeeze(0)
            )

            batch_labels.append(
                result["labels"].squeeze(0)
            )

            batch_attention_mask.append(
                result["attention_mask"].squeeze(0)
            )

            batch_pixel_values.append(
                result["pixel_values"]
            )

        # 文本Padding
        input_ids = pad_sequence(
            batch_input_ids,
            batch_first=True,
            padding_value=self.pad_id,
        )

        labels = pad_sequence(
            batch_labels,
            batch_first=True,
            padding_value=-100,
        )

        attention_mask = pad_sequence(
            batch_attention_mask,
            batch_first=True,
            padding_value=0,
        )

        # 图片拼接
        pixel_values = torch.cat(
            batch_pixel_values,
            dim=0,
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
        }