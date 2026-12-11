"""
Đẩy adapter LoRA đa ngôn ngữ đã fine-tune (thư mục ./lora-adapter) lên Hugging Face Hub
kèm theo Model Card mô tả 6 ngôn ngữ được hỗ trợ.
"""

import argparse
import os
from huggingface_hub import HfApi, create_repo

MODEL_CARD_TEMPLATE = """\
---
base_model: {base_model}
library_name: peft
tags:
  - lora
  - code-generation
  - multilingual-nl2code
  - python
  - cpp
  - java
  - javascript
  - go
  - csharp
---

# {repo_name} — Multilingual NL2Code LoRA Adapter (6 ngôn ngữ)

Adapter LoRA được fine-tune từ model nền **{base_model}** trên kết hợp dữ liệu
`ise-uiuc/Magicoder-OSS-Instruct-75K` và `deepmind/code_contests`, hỗ trợ sinh mã
lập trình từ ngôn ngữ tự nhiên cho **6 ngôn ngữ lập trình**:
- **Python** (`python`)
- **C++** (`cpp`)
- **Java** (`java`)
- **JavaScript / Node.js** (`javascript`)
- **Go** (`go`)
- **C#** (`csharp`)

## Cách sử dụng với `nl2code_pipeline`

```python
from nl2code_pipeline import config, pipeline

config.LOCAL_MODEL_NAME = "{base_model}"
config.LOCAL_ADAPTER_PATH = "{repo_id}"

res = pipeline.run_pipeline(
    "Viết hàm kiểm tra một số nguyên có phải số nguyên tố hay không.",
    language="cpp",  # hoặc: "python", "java", "javascript", "go", "csharp"
)
print(res.final_code)
```
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_dir", type=str, default="./lora-adapter")
    parser.add_argument("--repo_id", type=str, required=True)
    parser.add_argument("--base_model", type=str,
                         default=os.getenv("NL2CODE_LOCAL_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct"))
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKENNN", ""))
    args = parser.parse_args()

    if not args.hf_token:
        raise SystemExit(
            "Thiếu HF_TOKENNN. Lấy token (quyền Write) tại "
            "https://huggingface.co/settings/tokens, lưu vào Colab Secrets tên HF_TOKENNN "
            "rồi truyền qua --hf_token hoặc đặt biến môi trường HF_TOKENNN."
        )
    if not os.path.isdir(args.adapter_dir) or not os.path.exists(
        os.path.join(args.adapter_dir, "adapter_config.json")
    ):
        raise SystemExit(
            f"Thư mục {args.adapter_dir} chưa có adapter_config.json — hãy chạy bước fine-tune trước."
        )

    print(f"Đang tạo/kiểm tra repo trên Hugging Face: {args.repo_id} ...")
    create_repo(args.repo_id, token=args.hf_token, private=args.private, exist_ok=True)

    readme_path = os.path.join(args.adapter_dir, "README.md")
    repo_name = args.repo_id.split("/")[-1]
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(MODEL_CARD_TEMPLATE.format(
            base_model=args.base_model, repo_name=repo_name, repo_id=args.repo_id
        ))

    api = HfApi(token=args.hf_token)
    print(f"Đang tải toàn bộ nội dung {args.adapter_dir} lên Hugging Face Hub ...")
    api.upload_folder(
        folder_path=args.adapter_dir,
        repo_id=args.repo_id,
        commit_message="Upload multilingual NL2Code LoRA adapter (Python, C++, Java, JS, Go, C#)",
    )
    print(f"\n✅ Hoàn tất! Adapter đa ngôn ngữ đã lưu tại: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()