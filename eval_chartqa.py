import re
import json
import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from data import LlavaDataset


def normalize_answer(text):
    text = str(text).strip().lower()
    text = text.replace(",", "")
    text = text.replace("$", "")
    text = text.replace("£", "")
    text = text.replace("€", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,:;")


def extract_number(text):
    text = str(text).replace(",", "")

    matches = re.findall(
        r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
        text
    )

    if not matches:
        return None

    try:
        return float(matches[-1])
    except ValueError:
        return None


def relaxed_accuracy(prediction, ground_truth):

    pred = normalize_answer(prediction)
    gt = normalize_answer(ground_truth)

    if pred == gt:
        return True

    pred_num = extract_number(pred)
    gt_num = extract_number(gt)

    if pred_num is not None and gt_num is not None:

        if gt_num == 0:
            return abs(pred_num) < 1e-8

        error = abs(pred_num - gt_num) / abs(gt_num)

        return error <= 0.05

    return False


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="output/q3_pretrain"
    )

    parser.add_argument(
        "--data",
        default="data/chartqa_llava/test"
    )

    parser.add_argument(
        "--output",
        default="results/chartqa_base"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64
    )

    args = parser.parse_args()

    device = "cuda"

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载 Processor
    print("加载 Processor...")

    processor = LlavaProcessor.from_pretrained(
        args.model,
        use_fast=False,
    )

    tokenizer = processor.tokenizer

    # 批量生成时使用左侧 Padding
    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 加载模型
    print("加载模型...")

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to(device)

    model.eval()

    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # 3. 加载数据
    dataset = LlavaDataset(args.data)

    total = len(dataset)

    print("测试数据数量:", total)
    print("Batch Size:", args.batch_size)

    predictions = []
    correct = 0

    # 4. 批量推理
    for start in tqdm(
        range(0, total, args.batch_size),
        desc="ChartQA Evaluation"
    ):

        end = min(start + args.batch_size, total)

        batch_images = []
        batch_questions = []
        batch_answers = []
        batch_paths = []

        for index in range(start, end):

            question, answer, image_path = dataset[index]

            with Image.open(image_path) as img:
                image = img.convert("RGB")

            batch_images.append(image)
            batch_questions.append(str(question))
            batch_answers.append(str(answer))
            batch_paths.append(str(image_path))

        # 构造批量对话
        prompts = []

        for question in batch_questions:

            messages = [
                {
                    "role": "user",
                    "content": question,
                }
            ]

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            prompts.append(prompt)

        # 一次处理一批图片和问题
        inputs = processor(
            text=prompts,
            images=batch_images,
            padding=True,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(device)
            if torch.is_tensor(value)
            else value
            for key, value in inputs.items()
        }

        inputs["pixel_values"] = (
            inputs["pixel_values"].to(torch.bfloat16)
        )

        prompt_length = inputs["input_ids"].shape[1]

        # 批量生成
        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # 5. 提取每条生成结果
        generated_ids = outputs[:, prompt_length:]

        generated_texts = tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )

        for i, generated in enumerate(generated_texts):

            generated = generated.strip()

            answer = batch_answers[i]

            is_correct = relaxed_accuracy(
                generated,
                answer
            )

            if is_correct:
                correct += 1

            predictions.append({
                "index": start + i,
                "image": batch_paths[i],
                "question": batch_questions[i],
                "answer": answer,
                "prediction": generated,
                "correct": is_correct,
            })

        # 释放当前批次图片
        del inputs, outputs, generated_ids
        del batch_images

    # 6. 统计指标
    accuracy = correct / total if total else 0

    metrics = {
        "model": args.model,
        "dataset": args.data,
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "relaxed_accuracy": accuracy,
        "relaxed_accuracy_percent": accuracy * 100,
        "batch_size": args.batch_size,
    }

    # 7. 保存结果
    with open(
        output_dir / "predictions.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            predictions,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n========== ChartQA 测试结果 ==========")

    print("测试数量:", total)
    print("正确数量:", correct)
    print("错误数量:", total - correct)

    print(
        f"Relaxed Accuracy: {accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print("结果保存位置:", output_dir)


if __name__ == "__main__":
    main()
