
import json
from pathlib import Path

SOURCE_DIR = Path("data/beans_llava")
OUTPUT_DIR = Path("data/beans_llava_en")

SPLITS = ["train", "validation", "test"]

LABEL_MAP = {
    "健康": "Healthy",
    "豆锈病": "Bean Rust",
    "角斑病": "Angular Leaf Spot",
}

QUESTION = (
    "<image>\n"
    "What is the condition of this bean leaf?\n"
    "Answer with only one category: "
    "Healthy, Bean Rust, or Angular Leaf Spot."
)


def main():

    total = 0

    for split in SPLITS:

        source_json = SOURCE_DIR / split / "chat.json"
        output_folder = OUTPUT_DIR / split
        output_json = output_folder / "chat.json"

        if not source_json.is_file():
            raise FileNotFoundError(source_json)

        with open(source_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        converted = []

        for row in data:

            row = dict(row)

            conversations = [
                dict(item)
                for item in row["conversations"]
            ]

            if len(conversations) != 2:
                raise ValueError(
                    f"{split}: 样本 {row.get('id')} 不是单轮问答"
                )

            human = conversations[0]
            assistant = conversations[1]

            if human["from"] != "human":
                raise ValueError("第一条对话不是 human")

            if assistant["from"] != "gpt":
                raise ValueError("第二条对话不是 gpt")

            # 获取中文答案
            chinese_answer = assistant["value"].strip()

            if chinese_answer not in LABEL_MAP:
                raise ValueError(
                    f"发现未知标签: {chinese_answer}"
                )

            # 替换英文问题和答案
            human["value"] = QUESTION
            assistant["value"] = LABEL_MAP[chinese_answer]

            row["conversations"] = conversations

            converted.append(row)

        # 创建英文数据集目录
        output_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            output_json,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                converted,
                f,
                ensure_ascii=False,
                indent=2,
            )

        # 图片不复制，只建立软链接
        image_source = (
            SOURCE_DIR / split / "images_dl"
        )

        image_target = output_folder / "images_dl"

        if not image_source.is_dir():
            raise FileNotFoundError(image_source)

        if image_target.is_symlink():
            image_target.unlink()
        elif image_target.exists():
            raise FileExistsError(image_target)

        relative_target = Path(
            "../../beans_llava"
        ) / split / "images_dl"

        image_target.symlink_to(
            relative_target,
            target_is_directory=True,
        )

        total += len(converted)

        print(
            f"{split}: {len(converted)} 条英文问答转换完成"
        )

    print("\n转换全部完成！")
    print("总数据量:", total)
    print("输出目录:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

