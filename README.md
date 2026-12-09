---
base_model: Qwen/Qwen2.5-Coder-3B-Instruct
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

# qwen25-coder-multilang-lora — Multilingual NL2Code LoRA Adapter (6 ngôn ngữ)

Adapter LoRA được fine-tune từ model nền **Qwen/Qwen2.5-Coder-3B-Instruct** trên kết hợp dữ liệu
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

config.LOCAL_MODEL_NAME = "Qwen/Qwen2.5-Coder-3B-Instruct"
config.LOCAL_ADAPTER_PATH = "quy223/qwen25-coder-multilang-lora"

res = pipeline.run_pipeline(
    "Viết hàm kiểm tra một số nguyên có phải số nguyên tố hay không.",
    language="cpp",  # hoặc: "python", "java", "javascript", "go", "csharp"
)
print(res.final_code)
```
