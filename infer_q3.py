import argparse

import torch

from PIL import Image

from peft import PeftModel

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from data import LlavaDataset


BASE_DIR = "output/q3_siglip2_base"


def main():

    # 1. 命令行参数
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="output/q3_lora40k",
    )

    parser.add_argument(
        "--image",
        default=None,
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--question",
        default="Describe this image.",
    )

    args = parser.parse_args()

    # 2. 获取图片
    if args.image:

        image_path = args.image

    else:

        dataset = LlavaDataset(
            "data/cc3m"
        )

        _, reference_answer, image_path = (
            dataset[args.index]
        )

        print("参考答案:", reference_answer)

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    # 3. 加载Processor
    processor = LlavaProcessor.from_pretrained(
        args.checkpoint,
        local_files_only=True,
    )

    # 4. 加载基础模型
    base_model = LlavaForConditionalGeneration.from_pretrained(
        BASE_DIR,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # 5. 加载训练好的LoRA和Projector
    model = PeftModel.from_pretrained(
        base_model,
        args.checkpoint,
    )

    model = model.to("cuda")

    model.eval()

    # 6. 构造问题
    question = (
        "<image>\n" + args.question
    )

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    prompt = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # 7. 处理图片和文本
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

    # 8. 模型生成
    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,

            max_new_tokens=128,

            do_sample=False,

            use_cache=True,

            pad_token_id=(
                processor.tokenizer.pad_token_id
            ),

            eos_token_id=(
                processor.tokenizer.eos_token_id
            ),
        )

    # 9. 去掉原始输入Token
    answer_ids = output_ids[
        0,
        inputs["input_ids"].shape[1]:
    ]

    # 10. 解码生成结果
    answer = processor.tokenizer.decode(
        answer_ids,
        skip_special_tokens=True,
    )

    print("=" * 50)

    print("图片路径:", image_path)

    print("问题:", args.question)

    print("模型回答:", answer)


if __name__ == "__main__":

    main()