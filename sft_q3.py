
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

from peft import LoraConfig, get_peft_model

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
    get_linear_schedule_with_warmup,
)

from data import LlavaDataset


# ==========================================
# 1. 数据批处理
# ==========================================

class SFTCollator:

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer

    def __call__(self, batch):

        all_input_ids = []
        all_labels = []
        all_pixel_values = []

        for question, answer, image_path in batch:

            # 读取图片
            with Image.open(image_path) as source:
                image = source.convert("RGB")

            # 构建 Qwen3 对话模板
            prompt = self.tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )

            # 处理图片和问题
            prepared = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt",
            )

            question_ids = prepared["input_ids"]

            # 编码答案
            answer_ids = self.tokenizer(
                answer,
                add_special_tokens=False,
                return_tensors="pt",
            )["input_ids"]

            # 添加 EOS
            eos_id = self.tokenizer.eos_token_id

            eos = torch.tensor(
                [[eos_id]],
                dtype=torch.long,
            )

            # 拼接输入
            input_ids = torch.cat(
                [question_ids, answer_ids, eos],
                dim=1,
            )

            # 问题部分不计算 Loss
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

            all_input_ids.append(input_ids.squeeze(0))
            all_labels.append(labels.squeeze(0))

            all_pixel_values.append(
                prepared["pixel_values"].squeeze(0)
            )

        # 批次 Padding
        max_length = max(
            x.shape[0] for x in all_input_ids
        )

        pad_id = self.tokenizer.pad_token_id

        input_batch = []
        label_batch = []
        attention_batch = []

        for input_ids, labels in zip(
            all_input_ids,
            all_labels,
        ):

            pad_length = max_length - input_ids.shape[0]

            input_batch.append(
                torch.cat(
                    [
                        input_ids,
                        torch.full(
                            (pad_length,),
                            pad_id,
                            dtype=torch.long,
                        ),
                    ]
                )
            )

            label_batch.append(
                torch.cat(
                    [
                        labels,
                        torch.full(
                            (pad_length,),
                            -100,
                            dtype=torch.long,
                        ),
                    ]
                )
            )

            attention_batch.append(
                torch.cat(
                    [
                        torch.ones_like(input_ids),
                        torch.zeros(
                            pad_length,
                            dtype=torch.long,
                        ),
                    ]
                )
            )

        return {
            "input_ids": torch.stack(input_batch),
            "labels": torch.stack(label_batch),
            "attention_mask": torch.stack(attention_batch),
            "pixel_values": torch.stack(all_pixel_values),
        }


# ==========================================
# 2. 移动数据到 GPU
# ==========================================

def move_batch(batch, device):

    return {
        key: value.to(device)
        for key, value in batch.items()
    }


# ==========================================
# 3. 验证集
# ==========================================

def evaluate(model, dataloader, device):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():

        for batch in tqdm(
            dataloader,
            desc="Validation",
            leave=False,
        ):

            batch = move_batch(batch, device)

            batch["pixel_values"] = (
                batch["pixel_values"].to(torch.bfloat16)
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):

                outputs = model(**batch)

            batch_size = batch["input_ids"].shape[0]

            total_loss += outputs.loss.item() * batch_size
            total_samples += batch_size

    model.train()

    return total_loss / max(total_samples, 1)


# ==========================================
# 4. 保存最佳可训练参数
# ==========================================

def save_trainable_state(model, path):

    state = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    torch.save(state, path)


def load_trainable_state(model, path):

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    parameters = dict(model.named_parameters())

    with torch.no_grad():

        for name, value in state.items():

            if name not in parameters:
                raise KeyError(
                    f"找不到可训练参数: {name}"
                )

            parameters[name].copy_(
                value.to(
                    device=parameters[name].device,
                    dtype=parameters[name].dtype,
                )
            )


# ==========================================
# 5. 主训练程序
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="output/q3_pretrain",
    )

    parser.add_argument(
        "--data",
        default="data/beans_llava_en",
    )

    parser.add_argument(
        "--output",
        default="output/q3_beans_en_sft",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--grad-acc",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    device = torch.device("cuda")

    output_dir = Path(args.output)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_state_path = output_dir / "best_trainable.pt"

    # ======================================
    # 1. 加载 Processor
    # ======================================

    print("\n加载 Processor...")

    processor = LlavaProcessor.from_pretrained(
        args.model,
        local_files_only=True,
    )

    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = (
            processor.tokenizer.eos_token
        )

    # ======================================
    # 2. 加载预训练模型
    # ======================================

    print("\n加载 q3_pretrain...")

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    )

    # ======================================
    # 3. 冻结全部模型参数
    # ======================================

    for param in model.parameters():
        param.requires_grad = False

    # ======================================
    # 4. 解冻 Projector
    # ======================================

    projector = model.multi_modal_projector

    for param in projector.parameters():
        param.requires_grad = True

    # ======================================
    # 5. 给语言模型添加 LoRA
    # ======================================

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model.language_model = get_peft_model(
        model.language_model,
        lora_config,
    )

    # ======================================
    # 6. 参数统计
    # ======================================

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n========== 模型参数 ==========")

    print("总参数量:", total_params)

    print("可训练参数量:", trainable_params)

    print(
        "可训练比例:",
        f"{100 * trainable_params / total_params:.4f}%",
    )

    print("\nLoRA 参数结构:")

    model.language_model.print_trainable_parameters()

    # ======================================
    # 7. 梯度检查点
    # ======================================

    model.config.use_cache = False

    model.language_model.config.use_cache = False

    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    model.language_model.enable_input_require_grads()

    model = model.to(device)

    # ======================================
    # 8. 加载数据集
    # ======================================

    print("\n加载数据集...")

    train_dataset = LlavaDataset(
        f"{args.data}/train"
    )

    val_dataset = LlavaDataset(
        f"{args.data}/validation"
    )

    print("训练集:", len(train_dataset))
    print("验证集:", len(val_dataset))

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("训练集或验证集为空")

    collator = SFTCollator(processor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collator,
        persistent_workers=args.workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collator,
        persistent_workers=args.workers > 0,
    )

    # ======================================
    # 9. 创建优化器
    # ======================================

    projector_params = [
        p for p in projector.parameters()
        if p.requires_grad
    ]

    lora_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and "lora_" in name
    ]

    if not projector_params or not lora_params:
        raise RuntimeError(
            "Projector 或 LoRA 没有可训练参数"
        )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": projector_params,
                "lr": args.lr,
            },
            {
                "params": lora_params,
                "lr": args.lr,
            },
        ],
        weight_decay=0.01,
        fused=True,
    )

    # ======================================
    # 10. 学习率调度器
    # ======================================

    steps_per_epoch = math.ceil(
        len(train_loader) / args.grad_acc
    )

    total_steps = steps_per_epoch * args.epochs

    warmup_steps = int(total_steps * 0.05)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ======================================
    # 11. 正式训练
    # ======================================

    best_val_loss = float("inf")

    global_step = 0

    history = []

    print("\n========== 开始 SFT ==========")

    for epoch in range(args.epochs):

        model.train()

        optimizer.zero_grad(set_to_none=True)

        total_train_loss = 0.0
        total_samples = 0

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch + 1}/{args.epochs}",
        )

        for step, batch in progress:

            batch = move_batch(batch, device)

            batch["pixel_values"] = (
                batch["pixel_values"].to(torch.bfloat16)
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):

                outputs = model(**batch)

                loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"发现非有限 Loss: {loss.item()}"
                )

            batch_size = batch["input_ids"].shape[0]

            total_train_loss += loss.item() * batch_size
            total_samples += batch_size

            (loss / args.grad_acc).backward()

            # 累积梯度达到设定值后更新
            is_update_step = (
                (step + 1) % args.grad_acc == 0
                or (step + 1) == len(train_loader)
            )

            if is_update_step:

                # 最后一个不完整累积组进行梯度修正
                remainder = (step + 1) % args.grad_acc

                if remainder:
                    correction = args.grad_acc / remainder

                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.mul_(correction)

                torch.nn.utils.clip_grad_norm_(
                    [
                        p for p in model.parameters()
                        if p.requires_grad
                    ],
                    args.max_grad_norm,
                )

                optimizer.step()

                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                global_step += 1

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        train_loss = total_train_loss / max(
            total_samples,
            1,
        )

        # ==================================
        # 12. 验证
        # ==================================

        val_loss = evaluate(
            model,
            val_loader,
            device,
        )

        print(f"\nEpoch {epoch + 1} 训练 Loss: {train_loss:.4f}")

        print(f"Epoch {epoch + 1} 验证 Loss: {val_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "global_step": global_step,
        })

        # ==================================
        # 13. 保存最佳可训练参数
        # ==================================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_trainable_state(
                model,
                best_state_path,
            )

            print(
                "发现更好的模型，已保存最佳训练参数。"
            )

        with open(
            output_dir / "training_history.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                history,
                f,
                ensure_ascii=False,
                indent=2,
            )

    # ======================================
    # 14. 恢复最佳训练参数
    # ======================================

    print("\n恢复验证集 Loss 最低的参数...")

    load_trainable_state(
        model,
        best_state_path,
    )

    # ======================================
    # 15. 合并 LoRA
    # ======================================

    print("\n合并 LoRA...")

    model.language_model = (
        model.language_model.merge_and_unload()
    )

    model.config.use_cache = True

    # ======================================
    # 16. 保存完整模型
    # ======================================

    print("\n保存最终完整模型...")

    model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size="4GB",
    )

    processor.save_pretrained(output_dir)

    print("\n========== SFT 完成 ==========")

    print("最佳验证 Loss:", best_val_loss)

    print("模型保存位置:", output_dir)

    print("训练记录:", output_dir / "training_history.json")


if __name__ == "__main__":
    main()
