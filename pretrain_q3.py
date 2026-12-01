import argparse

import torch

from torch.utils.data import Subset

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

    # 1. 命令行参数
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data", default="data/cc3m"
    )

    parser.add_argument(
        "--output", default="output/q3_pretrain"
    )

    parser.add_argument(
        "--sample-count", type=int, default=40000
    )

    parser.add_argument(
        "--batch-size", type=int, default=4
    )

    parser.add_argument(
        "--grad-acc", type=int, default=4
    )

    parser.add_argument(
        "--workers", type=int, default=4
    )

    parser.add_argument(
        "--epochs", type=int, default=1
    )

    parser.add_argument(
        "--max-steps", type=int, default=-1
    )

    parser.add_argument(
        "--resume", default=None
    )

    args = parser.parse_args()

    # 2. 加载Processor
    processor = LlavaProcessor.from_pretrained(
        BASE_DIR,
        local_files_only=True,
    )

    # 3. 加载组装好的LLaVA模型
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

    # 4. 冻结整个模型
    for param in model.parameters():

        param.requires_grad = False

    # 5. 单独解冻Projector
    for param in model.multi_modal_projector.parameters():

        param.requires_grad = True

    # 可训练参数使用FP32，提高优化稳定性
    model.multi_modal_projector.float()

    # 6. 统计参数量
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("总参数量:", total_params)

    print("可训练参数量:", trainable_params)

    print(
        "可训练参数比例:",
        trainable_params / total_params * 100,
        "%"
    )

    # 7. 加载数据集
    full_dataset = LlavaDataset(
        args.data
    )

    if len(full_dataset) == 0:

        raise ValueError("数据集为空，请确认图片已经解压")

    count = min(
        args.sample_count,
        len(full_dataset)
    )

    # 随机抽取训练数据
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

    # 8. 创建Collator
    collator = LlavaCollator(
        processor
    )

    # 9. 训练参数
    training_args = TrainingArguments(

        output_dir=args.output,

        num_train_epochs=args.epochs,

        max_steps=args.max_steps,

        per_device_train_batch_size=args.batch_size,

        gradient_accumulation_steps=args.grad_acc,

        # Projector是新初始化的
        # 使用比LoRA更大的学习率
        learning_rate=1e-3,

        warmup_ratio=0.03,

        lr_scheduler_type="cosine",

        weight_decay=0.0,

        bf16=True,

        tf32=True,

        gradient_checkpointing=False,

        optim="adamw_torch_fused",

        dataloader_num_workers=args.workers,

        dataloader_pin_memory=True,

        dataloader_persistent_workers=args.workers > 0,

        dataloader_prefetch_factor=(
            2 if args.workers > 0 else None
        ),

        remove_unused_columns=False,

        label_names=["labels"],

        logging_steps=10,

        save_strategy="steps",

        save_steps=500,

        save_total_limit=1,

        report_to="tensorboard",

        seed=42,
    )

    # 10. 创建Trainer
    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        data_collator=collator,
    )

    # 11. 开始训练
    trainer.train(
        resume_from_checkpoint=args.resume
    )

    # 12. 保存完整的LLaVA模型
    trainer.save_model(args.output)

    processor.save_pretrained(args.output)

    print("Projector预训练完成")

    print("模型保存位置:", args.output)


if __name__ == "__main__":

    main()