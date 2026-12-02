import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from peft import LoraConfig, get_peft_model

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from data import LlavaDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ChartQADataset(Dataset):

    def __init__(self, root):
        self.dataset = LlavaDataset(root)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        question, answer, image_path = self.dataset[index]

        return {
            "question": str(question),
            "answer": str(answer),
            "image_path": str(image_path),
        }


class ChartQACollator:

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer

    def __call__(self, batch):

        images = []
        input_ids_list = []
        labels_list = []
        pixel_values_list = []

        for item in batch:

            with Image.open(item["image_path"]) as img:
                image = img.convert("RGB")

            question = item["question"]
            answer = item["answer"]

            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
            )

            full_text = self.tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )

            prompt_inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt",
            )

            full_inputs = self.processor(
                text=full_text,
                images=image,
                return_tensors="pt",
            )

            ids = full_inputs["input_ids"][0]
            labels = ids.clone()

            prompt_length = prompt_inputs["input_ids"].shape[1]

            labels[:prompt_length] = -100

            input_ids_list.append(ids)
            labels_list.append(labels)

            pixel_values_list.append(
                full_inputs["pixel_values"][0]
            )

        max_length = max(len(x) for x in input_ids_list)

        padded_ids = []
        padded_labels = []
        padded_masks = []

        for ids, labels in zip(input_ids_list, labels_list):

            pad_length = max_length - len(ids)

            padded_ids.append(
                torch.cat([
                    ids,
                    torch.full(
                        (pad_length,),
                        self.tokenizer.pad_token_id,
                        dtype=ids.dtype,
                    ),
                ])
            )

            padded_labels.append(
                torch.cat([
                    labels,
                    torch.full(
                        (pad_length,),
                        -100,
                        dtype=labels.dtype,
                    ),
                ])
            )

            padded_masks.append(
                torch.cat([
                    torch.ones_like(ids),
                    torch.zeros(
                        pad_length,
                        dtype=torch.long,
                    ),
                ])
            )

        return {
            "input_ids": torch.stack(padded_ids),
            "attention_mask": torch.stack(padded_masks),
            "labels": torch.stack(padded_labels),
            "pixel_values": torch.stack(pixel_values_list),
        }


def save_trainable(model, path):

    state = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    torch.save(state, path)


def restore_trainable(model, path):

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    params = dict(model.named_parameters())

    for name, value in state.items():

        params[name].data.copy_(
            value.to(
                device=params[name].device,
                dtype=params[name].dtype,
            )
        )


def evaluate(model, loader):

    model.eval()

    total_loss = 0
    count = 0

    with torch.inference_mode():

        for batch in tqdm(loader, desc="Validation", leave=False):

            batch = {
                k: v.cuda(non_blocking=True)
                for k, v in batch.items()
            }

            batch["pixel_values"] = (
                batch["pixel_values"].to(torch.bfloat16)
            )

            outputs = model(**batch)

            total_loss += outputs.loss.item()
            count += 1

    model.train()

    return total_loss / max(count, 1)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model", default="output/q3_pretrain")
    parser.add_argument("--train-data", default="data/chartqa_llava/train")
    parser.add_argument("--val-data", default="data/chartqa_llava/validation")
    parser.add_argument("--output", default="output/q3_chartqa_sft")

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-acc", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("加载 Processor...")

    processor = LlavaProcessor.from_pretrained(
        args.model,
        use_fast=False,
    )

    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = (
            processor.tokenizer.eos_token
        )

    print("加载模型...")

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )

    # 冻结全部参数
    for p in model.parameters():
        p.requires_grad = False

    # Projector 可训练
    for p in model.multi_modal_projector.parameters():
        p.requires_grad = True

    # Qwen3 LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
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

    model = model.cuda()
    model.config.use_cache = False
    model.train()

    # 可训练参数
    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    print("\n========== 参数统计 ==========")

    model.language_model.print_trainable_parameters()

    print(
        "Projector 参数:",
        sum(
            p.numel()
            for p in model.multi_modal_projector.parameters()
            if p.requires_grad
        ),
    )

    print(
        "总可训练参数:",
        sum(p.numel() for p in trainable_params),
    )

    # 数据集
    train_dataset = ChartQADataset(args.train_data)
    val_dataset = ChartQADataset(args.val_data)

    collator = ChartQACollator(processor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        collate_fn=collator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        collate_fn=collator,
    )

    print("训练数据:", len(train_dataset))
    print("验证数据:", len(val_dataset))

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=0.01,
    )

    total_steps = (
        len(train_loader) * args.epochs
        + args.grad_acc - 1
    ) // args.grad_acc

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
    )

    best_val_loss = float("inf")
    best_path = output_dir / "best_trainable.pt"

    history = []

    # 训练
    for epoch in range(args.epochs):

        model.train()

        total_loss = 0

        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch+1}/{args.epochs}",
        )

        for step, batch in progress:

            batch = {
                k: v.cuda(non_blocking=True)
                for k, v in batch.items()
            }

            batch["pixel_values"] = (
                batch["pixel_values"].to(torch.bfloat16)
            )

            outputs = model(**batch)

            loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError("Loss 出现 NaN 或 Inf")

            (loss / args.grad_acc).backward()

            total_loss += loss.item()

            if (
                (step + 1) % args.grad_acc == 0
                or step + 1 == len(train_loader)
            ):

                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    1.0,
                )

                optimizer.step()
                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        train_loss = total_loss / len(train_loader)

        val_loss = evaluate(model, val_loader)

        print(f"\nEpoch {epoch+1} 训练 Loss: {train_loss:.4f}")
        print(f"Epoch {epoch+1} 验证 Loss: {val_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        with open(
            output_dir / "training_history.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(history, f, ensure_ascii=False, indent=2)

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_trainable(
                model,
                best_path,
            )

            print("最佳参数已保存")

    # 恢复最佳参数
    print("\n恢复最佳参数...")

    restore_trainable(
        model,
        best_path,
    )

    # 合并 LoRA
    print("合并 LoRA...")

    model.language_model = (
        model.language_model.merge_and_unload()
    )

    model.config.use_cache = True

    # 保存完整模型
    print("保存完整模型...")

    model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size="4GB",
    )

    processor.save_pretrained(output_dir)

    print("\n========== SFT 完成 ==========")
    print("最佳验证 Loss:", best_val_loss)
    print("保存目录:", output_dir)


if __name__ == "__main__":
    main()
