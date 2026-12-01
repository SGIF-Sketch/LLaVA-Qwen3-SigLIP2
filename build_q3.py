from pathlib import Path

import torch
from PIL import Image
from accelerate import init_empty_weights

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoImageProcessor,
    SiglipVisionModel,
    LlavaConfig,
    LlavaForConditionalGeneration,
    LlavaProcessor,
)


# 模型路径
LLM_PATH = "/root/llava/models/Qwen3-4B-Instruct-2507"

VISION_PATH = "/root/llava/models/siglip2-base-patch16-384"

SAVE_DIR = Path("/root/llava/output/q3_siglip2_base")


def main():

    # 1. 加载语言模型的Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        LLM_PATH,
        local_files_only=True,
    )

    # 添加图片占位符
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<image>"]},
        replace_additional_special_tokens=False,
    )

    image_id = tokenizer.convert_tokens_to_ids("<image>")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 加载Qwen3语言模型
    llm = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    # 根据新增的Token调整Embedding
    if len(tokenizer) > llm.get_input_embeddings().num_embeddings:

        llm.resize_token_embeddings(len(tokenizer))

    # 3. 加载SigLIP2视觉编码器
    vision = SiglipVisionModel.from_pretrained(
        VISION_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )

    # 加载图片预处理器
    image_processor = AutoImageProcessor.from_pretrained(
        VISION_PATH,
        local_files_only=True,
    )

    # 4. 计算视觉Token数量
    image_tokens = (
        vision.config.image_size //
        vision.config.patch_size
    ) ** 2

    # 5. 创建LLaVA配置
    config = LlavaConfig(
        vision_config=vision.config,
        text_config=llm.config,
        image_token_index=image_id,
        image_seq_length=image_tokens,
        vision_feature_layer=-2,
        vision_feature_select_strategy="full",
        pad_token_id=tokenizer.pad_token_id,
    )

    config.eos_token_id = tokenizer.eos_token_id

    config.bos_token_id = tokenizer.bos_token_id

    # 6. 创建LLaVA空模型骨架
    # 避免重复初始化完整的4B模型
    with init_empty_weights():

        model = LlavaForConditionalGeneration(config)

    # 7. 替换成已经加载好的预训练模型
    model.vision_tower = vision

    model.language_model = llm

    # 8. 初始化Projector
    projector = model.multi_modal_projector

    projector.to_empty(device="cpu")

    projector.apply(model._init_weights)

    projector.to(dtype=torch.bfloat16)

    # 9. 创建LLaVA Processor
    processor = LlavaProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        patch_size=vision.config.patch_size,
        vision_feature_select_strategy="full",
        num_additional_image_tokens=0,
    )

    # 保存Qwen原本的对话模板
    processor.chat_template = tokenizer.chat_template

    # 保留Qwen的生成配置
    model.generation_config = llm.generation_config

    # 10. 验证图片占位符数量
    test = processor(
        text="<image>\nDescribe this image.",
        images=Image.new("RGB", (384, 384)),
        return_tensors="pt",
    )

    assert int(
        (test["input_ids"] == image_id).sum()
    ) == image_tokens

    assert not any(
        p.is_meta for p in model.parameters()
    )

    # 11. 保存组装后的模型
    SAVE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(
        SAVE_DIR,
        safe_serialization=True,
        max_shard_size="4GB",
    )

    processor.save_pretrained(SAVE_DIR)

    print("LLaVA组装成功")
    print("视觉维度:", vision.config.hidden_size)
    print("语言维度:", llm.config.hidden_size)
    print("图片Token数量:", image_tokens)
    print("Projector:", projector)
    print("保存位置:", SAVE_DIR)


if __name__ == "__main__":

    main()
    