import argparse

import torch

from torch.utils.data import Subset

from peft import (
    LoraConfig,
    get_peft_model,
)

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
    Trainer,
    TrainingArguments,
)

from data import (
    LlavaDataset,
    LlavaCollator,
)


BASE_DIR = "output/q3_siglip2_base"


def main():

    # ==============================
    # 1. 命令行参数
    # ==============================

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/cc3m",
    )

    parser.add_argument(
        "--output",
        default="output/q3_lora40k",
    )

    parser.add_argument(
        "--sample-count",
        type=int,
        default=40000,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--grad-acc",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--resume",
        default=None,
    )

    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
    )

    args = parser.parse_args()

    # ==============================
    # 2. 加载模型和Processor
    # ==============================

    processor = LlavaProcessor.from_pretrained(
        BASE_DIR,
        local_files_only=True,
    )

    model = LlavaForConditionalGeneration.from_pretrained(
        BASE_DIR,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # 训练时关闭KV Cache
    model.config.use_cache = False

    model.config.text_config.use_cache = False

    # ==============================
    # 3. 寻找LoRA目标层
    # ==============================

    target_modules = [
        name
        for name, module in model.named_modules()
        if name.startswith("language_model.")
        and name.endswith(
            (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            )
        )
    ]

    if not target_modules:

        raise RuntimeError("没有找到LoRA目标层")

    # ==============================
    # 4. 配置LoRA
    # ==============================

    lora_config = LoraConfig(

        r=32,

        lora_alpha=64,

        lora_dropout=0.0,

        target_modules=target_modules,

        bias="none",

        task_type="CAUSAL_LM",

        # Projector需要完整训练和保存
        modules_to_save=[
            "multi_modal_projector"
        ],
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    # 冻结视觉编码器
    for param in model.get_base_model().vision_tower.parameters():

        param.requires_grad = False

    model.print_trainable_parameters()

    # ==============================
    # 5. 加载训练数据
    # ==============================

    full_dataset = LlavaDataset(
        args.data
    )

    count = min(
        args.sample_count,
        len(full_dataset),
    )

    # 随机抽取指定数量的数据
    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(full_dataset),
        generator=generator,
    )[:count].tolist()

    train_dataset = Subset(
        full_dataset,
        indices,
    )

    print("训练数据数量:", len(train_dataset))

    # ==============================
    # 6. 创建Collator
    # ==============================

    collator = LlavaCollator(
        processor
    )

    # ==============================
    # 7. 训练参数
    # ==============================

    training_args = TrainingArguments(

        output_dir=args.output,

        num_train_epochs=args.epochs,

        max_steps=args.max_steps,

        per_device_train_batch_size=args.batch_size,

        gradient_accumulation_steps=args.grad_acc,

        learning_rate=2e-4,

        warmup_ratio=0.03,

        weight_decay=0.0,

        lr_scheduler_type="cosine",

        bf16=True,

        tf32=True,

        gradient_checkpointing=(
            args.gradient_checkpointing
        ),

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        } if args.gradient_checkpointing else None,

        optim="adamw_torch_fused",

        dataloader_num_workers=args.workers,

        dataloader_pin_memory=True,

        dataloader_persistent_workers=(
            args.workers > 0
        ),

        dataloader_prefetch_factor=(
            2 if args.workers > 0 else None
        ),

        remove_unused_columns=False,

        logging_steps=10,

        save_strategy="steps",

        save_steps=500,

        save_total_limit=2,

        report_to="tensorboard",

        seed=42,
    )

    # ==============================
    # 8. 创建Trainer
    # ==============================

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        data_collator=collator,
    )

    # ==============================
    # 9. 开始训练
    # ==============================

    trainer.train(
        resume_from_checkpoint=args.resume
    )

    # ==============================
    # 10. 保存模型
    # ==============================

    trainer.save_model(
        args.output
    )

    processor.save_pretrained(
        args.output
    )

    print("训练完成")

    print("模型保存位置:", args.output)


if __name__ == "__main__":

    main()
    