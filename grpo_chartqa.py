import re
import json
import random
import argparse
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from peft import LoraConfig, get_peft_model, PeftModel

from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from data import LlavaDataset


# ==========================================
# 1. 随机种子
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. 答案标准化
# ==========================================

def normalize_answer(text):

    text = str(text).lower().strip()

    text = text.replace(",", "")
    text = text.replace("$", "")
    text = text.replace("£", "")
    text = text.replace("€", "")

    text = re.sub(r"\s+", " ", text)

    return text.strip(" .,:;!?")

 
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


# ==========================================
# 3. Reward Function
# ==========================================

def calculate_reward(prediction, ground_truth):

    pred = normalize_answer(prediction)
    gt = normalize_answer(ground_truth)

    # 完全匹配
    if pred == gt:
        return 1.0

    pred_num = extract_number(pred)
    gt_num = extract_number(gt)

    # 数值答案：根据相对误差进行连续奖励
    if pred_num is not None and gt_num is not None:

        if gt_num == 0:
            error = abs(pred_num)
        else:
            error = abs(pred_num - gt_num) / abs(gt_num)

        if error <= 0.05:
            return 1.0

        # 误差越大，奖励越低
        return max(0.0, 1.0 - error / 0.20)

    # 文本答案：Token F1
    pred_tokens = pred.split()
    gt_tokens = gt.split()

    if not pred_tokens or not gt_tokens:
        return 0.0

    from collections import Counter

    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)

    common = sum(
        (pred_counter & gt_counter).values()
    )

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gt_tokens)

    f1 = (
        2 * precision * recall
        / (precision + recall)
    )

    return float(f1)


# ==========================================
# 4. 构建输入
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

    return {
        k: v.cuda()
        for k, v in inputs.items()
    }


# ==========================================
# 5. 计算生成序列的 Token Log Probability
# ==========================================

def get_completion_logps(
    model,
    full_ids,
    attention_mask,
    pixel_values,
    prompt_length,
    completion_mask,
    use_adapter=True,
):

    context = (
        nullcontext()
        if use_adapter
        else model.language_model.disable_adapter()
    )

    with context:

        outputs = model(
            input_ids=full_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            use_cache=False,
        )

        logits = outputs.logits

        # 第 i 个生成 Token 由前一个位置的 logits 预测
        logits = logits[
            :,
            prompt_length - 1:-1,
            :
        ]

        targets = full_ids[:, prompt_length:]

        log_probs = F.log_softmax(
            logits.float(),
            dim=-1,
        )

        token_logps = torch.gather(
            log_probs,
            dim=-1,
            index=targets.unsqueeze(-1),
        ).squeeze(-1)

        token_logps = token_logps * completion_mask

        return token_logps


# ==========================================
# 6. 生成候选答案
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

    model.eval()

    prompt_ids = inputs["input_ids"]

    prompt_mask = inputs["attention_mask"]

    prompt_length = prompt_ids.shape[1]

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

    completion_ids = outputs[:, prompt_length:]

    # 识别 EOS，EOS 本身也参与训练
    eos_id = processor.tokenizer.eos_token_id

    completion_mask = torch.ones_like(
        completion_ids,
        dtype=torch.float32,
    )

    if eos_id is not None:

        for i in range(len(completion_ids)):

            eos_positions = (
                completion_ids[i] == eos_id
            ).nonzero(as_tuple=True)[0]

            if len(eos_positions) > 0:

                first_eos = eos_positions[0].item()

                completion_mask[i, first_eos + 1:] = 0

    full_ids = outputs

    full_attention_mask = torch.cat(
        [
            prompt_mask.repeat(group_size, 1),
            completion_mask.long(),
        ],
        dim=1,
    )

    pixel_values = inputs["pixel_values"].repeat(
        group_size,
        *([1] * (inputs["pixel_values"].ndim - 1))
    )

    return (
        full_ids,
        full_attention_mask,
        pixel_values,
        prompt_length,
        completion_mask,
        completion_ids,
    )


# ==========================================
# 7. GRPO 核心损失
# ==========================================

def grpo_loss(
    new_logps,
    old_logps,
    ref_logps,
    advantages,
    completion_mask,
    beta,
    clip_epsilon,
):

    # Importance Sampling Ratio
    ratio = torch.exp(
        new_logps - old_logps
    )

    advantages = advantages.unsqueeze(1)

    unclipped = ratio * advantages

    clipped = torch.clamp(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    ) * advantages

    policy_loss = -torch.minimum(
        unclipped,
        clipped,
    )

    # KL 近似估计
    log_ratio = ref_logps - new_logps

    kl = (
        torch.exp(log_ratio)
        - log_ratio
        - 1.0
    )

    mask_sum = completion_mask.sum().clamp_min(1.0)

    policy_loss = (
        policy_loss * completion_mask
    ).sum() / mask_sum

    kl_loss = (
        kl * completion_mask
    ).sum() / mask_sum

    total_loss = policy_loss + beta * kl_loss

    return total_loss, policy_loss.detach(), kl_loss.detach()


# ==========================================
# 8. 主训练流程
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="output/q3_chartqa_sft"
    )

    parser.add_argument(
        "--data",
        default="data/chartqa_llava/train"
    )

    parser.add_argument(
        "--output",
        default="output/q3_chartqa_grpo"
    )

    parser.add_argument(
        "--group-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=0
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-6
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.04
    )

    parser.add_argument(
        "--clip-epsilon",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64
    )

    parser.add_argument(
        "--save-steps",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = "cuda"

    # ======================================
    # Processor
    # ======================================

    print("\n加载 Processor...")

    processor = LlavaProcessor.from_pretrained(
        args.model,
        use_fast=False,
    )

    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = (
            processor.tokenizer.eos_token
        )

    # ======================================
    # SFT Model
    # ======================================

    print("\n加载 SFT 模型...")

    model = LlavaForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )

    # 全部冻结
    for p in model.parameters():
        p.requires_grad = False

    # GRPO 阶段只更新语言模型 LoRA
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

    if args.resume:
        print("恢复 LoRA 检查点:", args.resume)

        model.language_model = PeftModel.from_pretrained(
            model.language_model,
            args.resume,
            is_trainable=True,
        )
    else:
        model.language_model = get_peft_model(
            model.language_model,
            lora_config,
        )

    model = model.cuda()

    model.config.use_cache = False

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    print("\n========== 参数统计 ==========")

    model.language_model.print_trainable_parameters()

    print(
        "实际可训练参数:",
        sum(p.numel() for p in trainable_params),
    )

    print(
        "Projector 是否训练:",
        any(
            p.requires_grad
            for p in model.multi_modal_projector.parameters()
        ),
    )

    # ======================================
    # Dataset
    # ======================================

    dataset = LlavaDataset(args.data)

    print("\n训练数据数量:", len(dataset))
    print("Group Size:", args.group_size)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=0.0,
    )

    model.train()

    global_step = 0
    skipped_groups = 0
    successful_updates = 0

    history = []
    resume_step = 0

    if args.resume:
        history_path = Path(args.resume).parent / "grpo_history.json"

        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)

        successful_updates = int(
            Path(args.resume).name.split("-")[-1]
        )

        history = history[:successful_updates]

        resume_step = history[-1]["step"]

        global_step = resume_step
        skipped_groups = global_step - successful_updates

        print("恢复已处理组数:", global_step)
        print("恢复有效更新次数:", successful_updates)
        print("恢复跳过组数:", skipped_groups)

    # ======================================
    # Training
    # ======================================

    for epoch in range(args.epochs):

        indices = list(range(len(dataset)))

        random.shuffle(indices)

        print(f"\n========== Epoch {epoch + 1} ==========")

        if args.resume and epoch == 0:
            indices = indices[resume_step:]

        progress = tqdm(
            indices,
            initial=resume_step if epoch == 0 else 0,
            total=len(dataset),
        )

        for index in progress:

            if (
                args.max_steps > 0
                and global_step >= args.max_steps
            ):
                break

            question, answer, image_path = dataset[index]

            with Image.open(image_path) as img:
                image = img.convert("RGB")

            inputs = prepare_prompt(
                processor,
                question,
                image,
            )

            # ------------------------------
            # 1. 生成 Group
            # ------------------------------

            (
                full_ids,
                attention_mask,
                pixel_values,
                prompt_length,
                completion_mask,
                completion_ids,
            ) = generate_group(
                model,
                processor,
                inputs,
                args.group_size,
                args.temperature,
                args.max_new_tokens,
            )

            generated_texts = (
                processor.tokenizer.batch_decode(
                    completion_ids,
                    skip_special_tokens=True,
                )
            )

            rewards = torch.tensor(
                [
                    calculate_reward(text, answer)
                    for text in generated_texts
                ],
                dtype=torch.float32,
                device=device,
            )

            # ------------------------------
            # 2. 计算 Advantage
            # ------------------------------

            reward_mean = rewards.mean()

            reward_std = rewards.std(
                unbiased=False
            )

            if reward_std.item() < 1e-6:

                skipped_groups += 1
                global_step += 1

                progress.set_postfix(
                    reward=f"{reward_mean.item():.2f}",
                    skipped=skipped_groups,
                    update=successful_updates,
                )

                del inputs, full_ids, pixel_values
                continue

            advantages = (
                rewards - reward_mean
            ) / (reward_std + 1e-4)

            # ------------------------------
            # 3. 计算 Old Policy Log Prob
            # ------------------------------

            model.eval()

            with torch.no_grad():

                old_logps = get_completion_logps(
                    model,
                    full_ids,
                    attention_mask,
                    pixel_values,
                    prompt_length,
                    completion_mask,
                    use_adapter=True,
                )

                # --------------------------
                # 4. 计算 Reference Log Prob
                # --------------------------

                ref_logps = get_completion_logps(
                    model,
                    full_ids,
                    attention_mask,
                    pixel_values,
                    prompt_length,
                    completion_mask,
                    use_adapter=False,
                )

            # ------------------------------
            # 5. 当前策略计算 Log Prob
            # ------------------------------

            model.train()

            new_logps = get_completion_logps(
                model,
                full_ids,
                attention_mask,
                pixel_values,
                prompt_length,
                completion_mask,
                use_adapter=True,
            )

            # ------------------------------
            # 6. GRPO Loss
            # ------------------------------

            loss, policy_loss, kl_loss = grpo_loss(
                new_logps,
                old_logps.detach(),
                ref_logps.detach(),
                advantages.detach(),
                completion_mask,
                args.beta,
                args.clip_epsilon,
            )

            # ------------------------------
            # 7. 参数更新
            # ------------------------------

            optimizer.zero_grad(set_to_none=True)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                max_norm=1.0,
            )

            optimizer.step()

            global_step += 1
            successful_updates += 1

            progress.set_postfix(
                reward=f"{reward_mean.item():.3f}",
                std=f"{reward_std.item():.3f}",
                loss=f"{loss.item():.4f}",
                kl=f"{kl_loss.item():.4f}",
                update=successful_updates,
                skipped=skipped_groups,
            )

            history.append({
                "step": global_step,
                "reward_mean": reward_mean.item(),
                "reward_std": reward_std.item(),
                "loss": loss.item(),
                "policy_loss": policy_loss.item(),
                "kl_loss": kl_loss.item(),
                "rewards": rewards.tolist(),
                "predictions": generated_texts,
                "answer": str(answer),
            })

            # ------------------------------
            # 8. 定期保存 Adapter
            # ------------------------------

            if (
                successful_updates % args.save_steps == 0
            ):

                checkpoint_dir = (
                    output_dir /
                    f"checkpoint-{successful_updates}"
                )

                model.language_model.save_pretrained(
                    checkpoint_dir
                )

                processor.save_pretrained(
                    checkpoint_dir
                )

                with open(
                    output_dir / "grpo_history.json",
                    "w",
                    encoding="utf-8",
                ) as f:

                    json.dump(
                        history,
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

                print(
                    "\n已保存检查点:",
                    checkpoint_dir,
                )

            del inputs, full_ids, pixel_values
            del new_logps, old_logps, ref_logps

        if (
            args.max_steps > 0
            and global_step >= args.max_steps
        ):
            break

    # ======================================
    # Training Summary
    # ======================================

    print("\n========== GRPO 训练结束 ==========")

    print("尝试组数:", global_step)
    print("成功更新次数:", successful_updates)
    print("跳过组数:", skipped_groups)

    if successful_updates == 0:
        raise RuntimeError(
            "没有有效参数更新，请检查奖励分布和候选答案。"
        )

    # ======================================
    # Save History
    # ======================================

    with open(
        output_dir / "grpo_history.json",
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
    # Merge LoRA
    # ======================================

    final_adapter = output_dir / "final_adapter"

    model.language_model.save_pretrained(final_adapter)

    print("最终 LoRA 已保存:", final_adapter)

    print("\n合并 LoRA...")

    model.language_model = (
        model.language_model.merge_and_unload()
    )

    model.config.use_cache = True

    print("保存完整 GRPO 模型...")

    model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size="4GB",
    )

    processor.save_pretrained(output_dir)

    print("\nGRPO 模型保存完成:", output_dir)


if __name__ == "__main__":
    main()
