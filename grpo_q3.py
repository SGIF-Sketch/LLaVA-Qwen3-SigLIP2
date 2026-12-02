import re
import json
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from peft import LoraConfig, get_peft_model

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from data import LlavaDataset


CLASSES = [
    "Healthy",
    "Bean Rust",
    "Angular Leaf Spot",
]


# ==========================================
# 1. Reward Function
# ==========================================

def calculate_reward(completion, answer):

    text = completion.strip().lower()

    found = []

    for name in CLASSES:
        pattern = (
            r"(?<!\w)"
            + re.escape(name.lower())
            + r"(?!\w)"
        )

        if re.search(pattern, text):
            found.append(name)

    if len(found) != 1:
        return -1.0, None

    predicted = found[0]

    if predicted == answer:
        return 1.0, predicted

    return -1.0, predicted


# ==========================================
# 2. Prompt Processing
# ==========================================

def prepare_prompt(processor, question, image):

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

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    )

    return inputs


# ==========================================
# 3. Group Sampling
# ==========================================

@torch.no_grad()
def generate_group(
    model,
    processor,
    inputs,
    group_size,
    temperature,
    max_new_tokens,
):

    device = next(model.parameters()).device

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    inputs["pixel_values"] = inputs[
        "pixel_values"
    ].to(torch.bfloat16)

    prompt_length = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )

    completions = []

    for output in outputs:

        text = processor.tokenizer.decode(
            output[prompt_length:],
            skip_special_tokens=True,
        ).strip()

        completions.append(text)

    return outputs, inputs, completions, prompt_length


# ==========================================
# 4. Completion Log Probability
# ==========================================

def get_log_probs(
    model,
    sequences,
    prompt_attention_mask,
    pixel_values,
    prompt_length,
    eos_token_id,
):

    group_size = sequences.shape[0]

    completion_ids = sequences[:, prompt_length:]

    completion_mask = torch.ones_like(
        completion_ids,
        dtype=torch.bool,
    )

    # EOS 后面的 Token 不参与 Loss
    for i in range(group_size):

        eos_positions = (
            completion_ids[i] == eos_token_id
        ).nonzero(as_tuple=True)[0]

        if len(eos_positions) > 0:

            first_eos = eos_positions[0].item()

            completion_mask[i, first_eos + 1:] = False

    attention_mask = torch.cat(
        [
            prompt_attention_mask.expand(
                group_size, -1
            ),
            completion_mask.long(),
        ],
        dim=1,
    )

    repeated_pixels = pixel_values.expand(
        group_size,
        *pixel_values.shape[1:],
    ).contiguous()

    outputs = model(
        input_ids=sequences,
        attention_mask=attention_mask,
        pixel_values=repeated_pixels,
        use_cache=False,
    )

    # Causal LM：前一个位置预测当前 Token
    logits = outputs.logits[
        :,
        prompt_length - 1:-1,
        :
    ].float()

    log_probs = F.log_softmax(
        logits,
        dim=-1,
    )

    token_log_probs = log_probs.gather(
        dim=-1,
        index=completion_ids.unsqueeze(-1),
    ).squeeze(-1)

    return token_log_probs, completion_mask


# ==========================================
# 5. GRPO Loss
# ==========================================

def calculate_grpo_loss(
    current_logps,
    old_logps,
    ref_logps,
    advantages,
    mask,
    beta,
    clip_epsilon,
):

    log_ratio = (
        current_logps - old_logps.detach()
    ).clamp(-20, 20)

    ratio = torch.exp(log_ratio)

    advantages = advantages.unsqueeze(1)

    surrogate1 = ratio * advantages

    surrogate2 = (
        torch.clamp(
            ratio,
            1 - clip_epsilon,
            1 + clip_epsilon,
        )
        * advantages
    )

    policy_loss = -torch.minimum(
        surrogate1,
        surrogate2,
    )

    mask_float = mask.float()

    denominator = mask_float.sum().clamp_min(1)

    policy_loss = (
        policy_loss * mask_float
    ).sum() / denominator

    # KL(current || reference) 的非负近似估计
    log_ref_ratio = ref_logps - current_logps

    kl = (
        torch.exp(log_ref_ratio.clamp(-20, 20))
        - log_ref_ratio
        - 1.0
    )

    kl_loss = (
        kl * mask_float
    ).sum() / denominator

    total_loss = policy_loss + beta * kl_loss

    return total_loss, policy_loss, kl_loss


# ==========================================
# 6. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="output/q3_beans_en_sft",
    )

    parser.add_argument(
        "--data",
        default="data/beans_llava_en/train",
    )

    parser.add_argument(
        "--output",
        default="output/q3_beans_en_grpo_test",
    )

    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.04,
    )

    parser.add_argument(
        "--clip-epsilon",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    if args.group_size < 2:
        raise ValueError("Group Size 至少为2")

    device = torch.device("cuda")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Processor
    print("\n加载 Processor...")

    processor = LlavaProcessor.from_pretrained(
        args.model,
    )

    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = (
            processor.tokenizer.eos_token
        )

    # 2. SFT Model
    print("\n加载 SFT 模型...")

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )

    # 3. Freeze original model
    for param in model.parameters():
        param.requires_grad = False

    # 4. LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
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

    model = model.to(device)

    # Gradient Checkpointing
    model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    model.language_model.enable_input_require_grads()

    # 保持 eval：关闭 Dropout，但仍允许梯度计算
    model.eval()

    model.config.use_cache = False
    model.language_model.config.use_cache = False

    print("\n========== 参数统计 ==========")

    model.language_model.print_trainable_parameters()

    # 5. Optimizer
    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    if not trainable_params:
        raise RuntimeError("没有可训练的 LoRA 参数")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=0.0,
    )

    # 6. Dataset
    dataset = LlavaDataset(args.data)

    if len(dataset) == 0:
        raise ValueError("训练集为空")

    print("\n训练数据数量:", len(dataset))
    print("Group Size:", args.group_size)

    history = []

    attempts = 0
    successful_updates = 0
    skipped_groups = 0

    # 7. GRPO
    for epoch in range(args.epochs):

        print(f"\n========== Epoch {epoch + 1} ==========")

        indices = torch.randperm(len(dataset)).tolist()

        progress = tqdm(indices)

        for index in progress:

            if args.max_steps > 0 and attempts >= args.max_steps:
                break

            question, answer, image_path = dataset[index]

            if answer not in CLASSES:
                raise ValueError(f"未知标签: {answer}")

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            inputs = prepare_prompt(
                processor,
                question,
                image,
            )

            # ==================================
            # A. Group Sampling
            # ==================================

            sequences, inputs, completions, prompt_length = (
                generate_group(
                    model,
                    processor,
                    inputs,
                    args.group_size,
                    args.temperature,
                    args.max_new_tokens,
                )
            )

            # ==================================
            # B. Reward
            # ==================================

            rewards = []

            for completion in completions:

                reward, prediction = calculate_reward(
                    completion,
                    answer,
                )

                rewards.append(reward)

            rewards_tensor = torch.tensor(
                rewards,
                dtype=torch.float32,
                device=device,
            )

            reward_mean = rewards_tensor.mean()

            reward_std = rewards_tensor.std(
                unbiased=False
            )

            attempts += 1

            # 无奖励差异则跳过
            if reward_std.item() < 1e-6:

                skipped_groups += 1

                progress.set_postfix(
                    reward=f"{reward_mean.item():.2f}",
                    skipped=skipped_groups,
                    update=successful_updates,
                )

                del sequences, inputs

                continue

            # ==================================
            # C. Group Advantage
            # ==================================

            advantages = (
                rewards_tensor - reward_mean
            ) / (reward_std + 1e-4)

            prompt_attention_mask = inputs[
                "attention_mask"
            ]

            pixel_values = inputs[
                "pixel_values"
            ]

            # ==================================
            # D. Old Policy Log Probability
            # ==================================

            with torch.no_grad():

                old_logps, completion_mask = get_log_probs(
                    model,
                    sequences,
                    prompt_attention_mask,
                    pixel_values,
                    prompt_length,
                    processor.tokenizer.eos_token_id,
                )

                old_logps = old_logps.detach()

                # ==================================
                # E. Reference Policy
                # ==================================

                with model.language_model.disable_adapter():

                    ref_logps, ref_mask = get_log_probs(
                        model,
                        sequences,
                        prompt_attention_mask,
                        pixel_values,
                        prompt_length,
                        processor.tokenizer.eos_token_id,
                    )

                    ref_logps = ref_logps.detach()

            if not torch.equal(completion_mask, ref_mask):
                raise RuntimeError("Reference Mask 不一致")

            # ==================================
            # F. Current Policy
            # ==================================

            optimizer.zero_grad(set_to_none=True)

            current_logps, current_mask = get_log_probs(
                model,
                sequences,
                prompt_attention_mask,
                pixel_values,
                prompt_length,
                processor.tokenizer.eos_token_id,
            )

            if not torch.equal(completion_mask, current_mask):
                raise RuntimeError("Current Mask 不一致")

            # ==================================
            # G. GRPO Loss
            # ==================================

            loss, policy_loss, kl_loss = calculate_grpo_loss(
                current_logps,
                old_logps,
                ref_logps,
                advantages,
                completion_mask,
                args.beta,
                args.clip_epsilon,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("GRPO Loss 出现 NaN 或 Inf")

            # ==================================
            # H. Backward
            # ==================================

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params,
                max_norm=1.0,
            )

            has_gradient = any(
                p.grad is not None
                and torch.isfinite(p.grad).all()
                and p.grad.abs().sum().item() > 0
                for p in trainable_params
            )

            if not has_gradient:
                raise RuntimeError("LoRA 梯度为零")

            optimizer.step()

            successful_updates += 1

            # ==================================
            # I. Log
            # ==================================

            record = {
                "epoch": epoch + 1,
                "step": attempts,
                "update": successful_updates,
                "image": str(image_path),
                "answer": answer,
                "completions": completions,
                "rewards": rewards,
                "reward_mean": reward_mean.item(),
                "reward_std": reward_std.item(),
                "advantages": advantages.detach().cpu().tolist(),
                "loss": loss.item(),
                "policy_loss": policy_loss.item(),
                "kl_loss": kl_loss.item(),
                "grad_norm": float(grad_norm),
            }

            history.append(record)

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

            progress.set_postfix(
                reward=f"{reward_mean.item():.2f}",
                loss=f"{loss.item():.4f}",
                kl=f"{kl_loss.item():.4f}",
                update=successful_updates,
            )

            del current_logps
            del old_logps
            del ref_logps
            del loss
            del sequences
            del inputs

    # ======================================
    # 8. Save
    # ======================================

    print("\n========== GRPO 训练结束 ==========")

    print("尝试采样组数:", attempts)
    print("成功更新次数:", successful_updates)
    print("跳过组数:", skipped_groups)

    if successful_updates == 0:
        raise RuntimeError(
            "没有产生有效参数更新，未保存训练结果"
        )

    adapter_dir = output_dir / "adapter"

    model.language_model.save_pretrained(
        adapter_dir,
        safe_serialization=True,
    )

    processor.save_pretrained(output_dir)

    config = {
        "base_model": args.model,
        "group_size": args.group_size,
        "temperature": args.temperature,
        "learning_rate": args.lr,
        "beta": args.beta,
        "successful_updates": successful_updates,
        "skipped_groups": skipped_groups,
    }

    with open(
        output_dir / "grpo_config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(config, f, indent=2)

    print("\nAdapter 保存位置:", adapter_dir)
    print("训练记录:", output_dir / "training_history.json")
    print("\nGRPO 训练完成！")


if __name__ == "__main__":
    main()