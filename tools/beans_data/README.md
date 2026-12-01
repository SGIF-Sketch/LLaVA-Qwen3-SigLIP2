# 豆叶病害识别数据转换包

数据来源：[Makerere AI Lab 的 beans 数据集](https://huggingface.co/datasets/AI-Lab-Makerere/beans)，数据集卡标注 MIT 许可。原始数据有 1,034 张训练图、133 张验证图、128 张测试图，类别为健康、豆锈病、角斑病。原图由公开数据源下载，不包含在本转换包中。

## 在云服务器运行

在 VS Code Remote SSH 的终端打开你的 `/root/llava` 项目。把本包中的 `prepare_beans.py` 上传到 `/root/llava/`，然后运行：

```bash
cd /root/llava
python -m pip install 'huggingface_hub>=0.25,<1'
python prepare_beans.py
```

脚本将从 Hugging Face 下载约 180 MB 原图，产生：

```text
data/beans_llava/
  train/chat.json
  train/images.zip
  validation/chat.json
  validation/images.zip
  test/chat.json
  test/images.zip
  source.json
```

每条样本格式与你现有 CC3M `data_q3.py` 读取的格式一致，例如：

```json
{"id":"beans_train_000000","image":"train_000000.jpg","conversations":[{"from":"human","value":"<image>\n这张豆叶的状态属于哪一类？只回答：健康、豆锈病或角斑病。"},{"from":"gpt","value":"角斑病"}]}
```

按你已有 `train_q3.py` 的参数，把训练数据目录改为 `data/beans_llava/train`，输出目录另起一个名字。不要把 validation 或 test 合入训练集。

如果已经手动下载三个原始 ZIP，可把它们放到 `data/beans_source/data/`，然后执行 `python prepare_beans.py --no-download`。

这是一项照片中的豆叶类别筛查实验。模型输出需要与实际田间情况核对；数据量较小，而且新初始化的多模态投影层需要先具备图文对齐能力。
