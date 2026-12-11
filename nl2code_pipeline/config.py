"""
Cấu hình chung cho hệ thống sinh mã lập trình ĐA NGÔN NGỮ từ ngôn ngữ tự nhiên (Multilingual NL2Code).

Hỗ trợ 6 ngôn ngữ lập trình:
  1. Python (python)
  2. C++ (cpp)
  3. Java (java)
  4. JavaScript / Node.js (javascript)
  5. Go (go)
  6. C# (csharp)

Chạy hoàn toàn bằng model cục bộ (Qwen/Qwen2.5-Coder-3B-Instruct + LoRA adapter)
trên GPU của Google Colab, không gọi bất kỳ API trả phí nào.
"""

import os

# ==== Model nền (Pretrained Base Model) ====
LOCAL_MODEL_NAME = os.getenv("NL2CODE_LOCAL_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct")

# ==== Adapter LoRA (Model đã fine-tune đa ngôn ngữ) ====
LOCAL_ADAPTER_PATH = os.getenv("NL2CODE_LOCAL_ADAPTER", "")

LOCAL_MAX_NEW_TOKENS = 768
LOCAL_DEVICE = os.getenv("NL2CODE_LOCAL_DEVICE", "cuda")  # "cuda" hoặc "cpu"

# Token Hugging Face (lấy từ Google Colab Secrets với tên HF_TOKENNN)
HF_TOKENNN = os.getenv("HF_TOKENNN", "")

# ==== Danh sách 6 ngôn ngữ lập trình được hỗ trợ ====
SUPPORTED_LANGUAGES = ["python", "cpp", "java", "javascript", "go", "csharp"]

LANGUAGE_INFO = {
    "python": {
        "display_name": "Python",
        "extension": ".py",
        "fence_tags": ["python", "py", "python3"],
        "aliases": ["python", "py", "python3"],
        "gradio_lang": "python",
        "example_fn": "is_prime",
        "example_assert": "assert is_prime(7) == True\nassert is_prime(10) == False",
    },
    "cpp": {
        "display_name": "C++",
        "extension": ".cpp",
        "fence_tags": ["cpp", "c++", "cc", "cxx"],
        "aliases": ["cpp", "c++", "cc", "cxx"],
        "gradio_lang": "cpp",
        "example_fn": "is_prime",
        "example_assert": "assert(is_prime(7) == true);\nassert(is_prime(10) == false);",
    },
    "java": {
        "display_name": "Java",
        "extension": ".java",
        "fence_tags": ["java"],
        "aliases": ["java"],
        "gradio_lang": "java",
        "example_fn": "isPrime",
        "example_assert": "Solution s = new Solution();\nif (!s.isPrime(7) || s.isPrime(10)) throw new AssertionError();",
    },
    "javascript": {
        "display_name": "JavaScript",
        "extension": ".js",
        "fence_tags": ["javascript", "js", "node", "nodejs"],
        "aliases": ["javascript", "js", "node", "nodejs"],
        "gradio_lang": "javascript",
        "example_fn": "isPrime",
        "example_assert": "console.assert(isPrime(7) === true);\nconsole.assert(isPrime(10) === false);",
    },
    "go": {
        "display_name": "Go",
        "extension": ".go",
        "fence_tags": ["go", "golang"],
        "aliases": ["go", "golang"],
        "gradio_lang": "go",
        "example_fn": "isPrime",
        "example_assert": "if !isPrime(7) || isPrime(10) { panic(\"Test failed\") }",
    },
    "csharp": {
        "display_name": "C#",
        "extension": ".cs",
        "fence_tags": ["csharp", "cs", "c#"],
        "aliases": ["csharp", "cs", "c#", "dotnet"],
        "gradio_lang": "c",
        "example_fn": "IsPrime",
        "example_assert": "Debug.Assert(IsPrime(7) == true);\nDebug.Assert(IsPrime(10) == false);",
    },
}


def normalize_language(lang: str) -> str:
    """Chuẩn hóa tên ngôn ngữ người dùng nhập (vd: 'C++', 'c#', 'JS', 'Golang')
    về mã chuẩn trong SUPPORTED_LANGUAGES."""
    if not lang:
        return "python"
    cleaned = lang.strip().lower()
    for canon, info in LANGUAGE_INFO.items():
        if cleaned == canon or cleaned == info["display_name"].lower() or cleaned in info["aliases"]:
            return canon
    raise ValueError(
        f"Ngôn ngữ '{lang}' chưa được hỗ trợ. Các ngôn ngữ hỗ trợ: "
        + ", ".join(f"{v['display_name']} ({k})" for k, v in LANGUAGE_INFO.items())
    )


# ==== Tham số vòng lặp sinh mã - kiểm thử - tự sửa lỗi (Self-Debugging) ====
MAX_ITERATIONS = 3
NUM_CANDIDATES_PER_ROUND = 2
PASS_THRESHOLD = 1.0

# ==== Sandbox ====
SANDBOX_TIMEOUT_SEC = 12
SANDBOX_WORKDIR = os.getenv("NL2CODE_SANDBOX_DIR", "/content/nl2code_sandbox")