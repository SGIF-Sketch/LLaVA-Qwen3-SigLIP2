
import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from peft import PeftModel

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from data import LlavaDataset


# 三种英文类别
CLASSES = [
    "Healthy",
    "Bean Rust",
    "Angular Leaf Spot",
]


def get_class(text):
    """
    从模型生成的文本中提取分类结果。
    兼容大小写、句子和部分标点。
    """

    text = text.lower().strip()

    # 优先匹配完整类别名称
    found = [
        name for name in CLASSES
        if re.search(
            r"(?<![a-z])" + re.escape(name.lower()) + r"(?![a-z])",
            text
        )
    ]

    if len(found) == 1:
        return found[0]

    return "无法识别"


def calculate_metrics(records):

    confusion = {
        actual: {
            pred: 0 for pred in CLASSES + ["无法识别"]
        }
        for actual in CLASSES
    }

    correct = 0
    total = len(records)

    for item in records:

        actual = item["answer"]
        pred = item["predicted_class"]

        confusion[actual][pred] += 1

        if actual == pred:
            correct += 1

    per_class = {}
    f1_list = []
    precision_list = []
    recall_list = []

    for name in CLASSES:

        tp = confusion[name][name]

        fp = sum(
            confusion[other][name]
            for other in CLASSES
            if other != name
        )

        fn = sum(
            confusion[name][other]
            for other in CLASSES
            if other != name
        )

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[name].values()),
        }

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "macro_precision": sum(precision_list) / len(CLASSES),
        "macro_recall": sum(recall_list) / len(CLASSES),
        "macro_f1": sum(f1_list) / len(CLASSES),

        "invalid_predictions": sum(
            item["predicted_class"] == "无法识别"
            for item in records
        ),

        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/beans_llava_en/test",
    )

    parser.add_argument(
        "--model",
        default="output/q3_pretrain",
    )

    parser.add_argument(
        "--adapter",
        default=None,
    )

    parser.add_argument(
        "--output",
        default="results/pretrain_en",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    # ==================================
    # 1. 加载 Processor
    # ==================================

    print("加载 Processor...")

    processor = LlavaProcessor.from_pretrained(
        args.model,
        local_files_only=True,
    )

    # ==================================
    # 2. 加载模型
    # ==================================

    print("加载预训练模型...")

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # ==================================
    # 3. 可选加载 LoRA
    # ==================================

    if args.adapter:

        print("加载 LoRA Adapter...")

        model = PeftModel.from_pretrained(
            model,
            args.adapter,
        )

    # ==================================
    # 4. 放入 GPU
    # ==================================

    model = model.to("cuda")
    model.eval()

    # ==================================
    # 5. 加载测试集
    # ==================================

    dataset = LlavaDataset(args.data)

    count = len(dataset)

    if args.max_samples is not None:
        count = min(count, args.max_samples)

    if count == 0:
        raise ValueError("测试集为空")

    print("测试数据数量:", count)

    # ==================================
    # 6. 逐张图片推理
    # ==================================

    records = []

    for index in tqdm(range(count)):

        question, answer, image_path = dataset[index]

        if answer not in CLASSES:
            raise ValueError(
                f"第 {index} 条数据存在未知标签: {answer}"
            )

        # 读取图片
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        # 构造 Qwen3 对话模板
        prompt = processor.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": question,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

        # 图片和文本一起处理
        inputs = processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        )

        inputs = {
            key: value.to("cuda")
            for key, value in inputs.items()
        }

        inputs["pixel_values"] = (
            inputs["pixel_values"].to(torch.bfloat16)
        )

        # 生成答案
        with torch.inference_mode():

            output_ids = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )

        # 只解码新生成的 Token
        generated_ids = output_ids[
            0, inputs["input_ids"].shape[1]:
        ]

        prediction = processor.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        predicted_class = get_class(prediction)

        records.append({
            "index": index,
            "image": str(image_path),
            "question": question,
            "answer": answer,
            "prediction": prediction,
            "predicted_class": predicted_class,
            "correct": predicted_class == answer,
        })

    # ==================================
    # 7. 计算指标
    # ==================================

    metrics = calculate_metrics(records)

    # ==================================
    # 8. 保存结果
    # ==================================

    output_dir = Path(args.output)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_dir / "predictions.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            records,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metrics,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # ==================================
    # 9. 打印结果
    # ==================================

    print("\n========== Baseline 测试结果 ==========")

    print("测试数量:", metrics["total"])
    print("正确数量:", metrics["correct"])

    print(
        f"Accuracy: {metrics['accuracy']:.4f}"
    )

    print(
        f"Macro Precision: {metrics['macro_precision']:.4f}"
    )

    print(
        f"Macro Recall: {metrics['macro_recall']:.4f}"
    )

    print(
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    print(
        "无法识别:",
        metrics["invalid_predictions"],
    )

    print("\n各类别结果:")

    for name, result in metrics["per_class"].items():

        print(
            f"{name}: "
            f"P={result['precision']:.4f}, "
            f"R={result['recall']:.4f}, "
            f"F1={result['f1']:.4f}, "
            f"样本数={result['support']}"
        )

    print("\n混淆矩阵:")

    print(
        json.dumps(
            metrics["confusion_matrix"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n预测结果:", output_dir / "predictions.json")
    print("评估指标:", output_dir / "metrics.json")


if __name__ == "__main__":
    main()

