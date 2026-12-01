# LLaVA-Qwen3-SigLIP2

基于 Qwen3-4B 与 SigLIP2 的视觉语言模型构建及领域微调项目。

## 项目简介

本项目基于 Hugging Face Transformers 实现 LLaVA 多模态模型的自主组装，使用 SigLIP2 作为视觉编码器、Qwen3-4B 作为语言模型，并通过 MLP Projector 实现视觉特征与语言特征的对齐。

项目采用两阶段训练方案，首先利用 CC3M 图文数据进行视觉语言特征对齐，随后通过 LoRA 完成领域视觉问答监督微调。

## 模型架构

| 模块 | 配置 |
|---|---|
| Vision Encoder | SigLIP2-Base-Patch16-384 |
| Language Model | Qwen3-4B-Instruct-2507 |
| Projector | Two-layer MLP + GELU |
| Image Resolution | 384 × 384 |
| Image Tokens | 576 |
| Vision Hidden Size | 768 |
| Language Hidden Size | 2560 |

模型数据流：

Image → SigLIP2 → MLP Projector → Multimodal Embeddings → Qwen3 → Text Response

## 训练策略

### Stage 1: Vision-Language Alignment

- 数据集：LLaVA-CC3M-Pretrain-595K
- 随机抽取40,000条图文数据
- 冻结视觉编码器和语言模型
- 全量训练 Multi-modal Projector
- 使用 BF16 混合精度和 SDPA 注意力机制

### Stage 2: Supervised Fine-tuning

计划使用自建茶艺视觉问答数据集进行领域监督微调。

- 操作步骤识别
- 错误操作判断
- 茶具识别
- 操作规范问答
- LoRA 与 Projector 联合训练

## 预训练配置

| Parameter | Value |
|---|---|
| Total Parameters | 4,124,168,960 |
| Trainable Parameters | 8,524,800 |
| Trainable Ratio | 0.2067% |
| Training Samples | 40,000 |
| Batch Size | 4 |
| Gradient Accumulation | 4 |
| Learning Rate | 1e-3 |
| Epochs | 1 |
| Precision | BF16 |
| GPU Memory | 48GB |

## 项目结构

```text
LLaVA-Qwen3-SigLIP2/
├── build_q3.py
├── data.py
├── pretrain_q3.py
├── infer_pretrain.py
├── train_q3.py
├── infer_q3.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 环境配置

```bash
pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

## 模型下载

```bash
huggingface-cli download \
  Qwen/Qwen3-4B-Instruct-2507 \
  --local-dir models/Qwen3-4B-Instruct-2507

huggingface-cli download \
  google/siglip2-base-patch16-384 \
  --local-dir models/siglip2-base-patch16-384
```

## 数据集下载

```bash
huggingface-cli download \
  liuhaotian/LLaVA-CC3M-Pretrain-595K \
  chat.json images.zip \
  --repo-type dataset \
  --local-dir data/cc3m

python -m zipfile -e \
  data/cc3m/images.zip \
  data/cc3m/images_dl
```

## 模型组装

```bash
python build_q3.py
```

## Projector 预训练

```bash
python pretrain_q3.py \
  --sample-count 40000 \
  --batch-size 4 \
  --grad-acc 4 \
  --workers 4 \
  --epochs 1 \
  --output output/q3_pretrain
```

## 模型推理

```bash
python infer_pretrain.py \
  --checkpoint output/q3_pretrain \
  --image test.jpg \
  --question "Describe this image."
```

## 项目进度

- [x] Qwen3 与 SigLIP2 模型组装
- [x] 多模态 Projector 构建
- [x] Dataset 与 Data Collator 实现
- [x] CC3M 数据集加载与随机采样
- [x] Projector 预训练流程跑通
- [ ] 完整预训练结果评估
- [ ] 自建茶艺视觉问答数据集
- [ ] LoRA 监督微调
- [ ] 模型对比与消融实验
- [ ] 强化学习后训练探索

## References

- [LLaVA](https://github.com/haotian-liu/LLaVA)
- [Qwen3](https://github.com/QwenLM/Qwen3)
- [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-384)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
