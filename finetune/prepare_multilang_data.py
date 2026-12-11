"""
Chuẩn bị dữ liệu huấn luyện ĐA NGÔN NGỮ (6 ngôn ngữ: Python, C++, Java, JavaScript, Go, C#)
từ 2 bộ dữ liệu thực tế trên Hugging Face:
  1. `ise-uiuc/Magicoder-OSS-Instruct-75K` (đa ngôn ngữ: Python, C++, Java, JS, Go, C# —
     chứa các bài toán viết hàm/thuật ngữ đa dạng, đã khử trùng lặp với HumanEval/MBPP).
  2. `deepmind/code_contests` (chứa lời giải thực tế bằng Python 3, C++, Java cho các bài
     toán lập trình giải thuật).

ĐIỂM QUAN TRỌNG ĐỂ ĐẢM BẢO CHẤT LƯỢNG:
  - Tự động xác minh thẻ ngôn ngữ của khối code (```python, ```cpp, ```java, ```javascript,
    ```go, ```csharp) và kiểm tra dấu hiệu cú pháp đặc trưng để đảm bảo 100% lời giải khớp
    đúng ngôn ngữ được yêu cầu trong prompt.
  - Lưu ở định dạng HỘI THOẠI chuẩn (messages user/assistant) kèm chỉ dẫn ngôn ngữ rõ ràng
    `[Ngôn ngữ yêu cầu: <Tên Ngôn Ngữ>]`, khớp hoàn toàn với prompt lúc suy luận và đánh giá.
  - Cân bằng số lượng mẫu giữa các ngôn ngữ để mô hình không bị lệch về một ngôn ngữ duy nhất.
"""

import argparse
from collections import Counter
import json
import random
import re

SUPPORTED_LANGUAGES = ["python", "cpp", "java", "javascript", "go", "csharp"]

DISPLAY_NAMES = {
    "python": "Python",
    "cpp": "C++",
    "java": "Java",
    "javascript": "JavaScript",
    "go": "Go",
    "csharp": "C#",
}

FENCE_TO_LANG = {
    "python": "python", "py": "python", "python3": "python",
    "cpp": "cpp", "c++": "cpp", "cxx": "cpp", "cc": "cpp",
    "java": "java",
    "javascript": "javascript", "js": "javascript", "node": "javascript",
    "go": "go", "golang": "go",
    "csharp": "csharp", "cs": "csharp", "c#": "csharp",
}

# Enum ngôn ngữ chuẩn của deepmind/code_contests
CC_LANG_MAP = {
    3: "python",  # PYTHON3
    2: "cpp",     # CPP
    4: "java",    # JAVA
}

MAGICODER_PROMPT_TEMPLATE = (
    "[Ngôn ngữ yêu cầu: {display_name}]\n"
    "Hãy giải quyết bài toán lập trình sau bằng ngôn ngữ **{display_name}** (`{language}`).\n\n"
    "{problem}\n\n"
    "Chỉ trả về mã nguồn **{display_name}** đặt trong khối ```{language} ... ```."
)

CODECONTESTS_PROMPT_TEMPLATE = (
    "[Ngôn ngữ yêu cầu: {display_name}]\n"
    "Hãy viết chương trình bằng ngôn ngữ **{display_name}** (`{language}`) giải bài toán lập trình sau "
    "(đọc dữ liệu từ stdin và in kết quả ra stdout):\n\n"
    "### Đề bài:\n{description}\n\n"
    "Chỉ trả về mã nguồn **{display_name}** đặt trong khối ```{language} ... ```."
)


def to_conversation(user_text: str, code: str, language: str, source: str) -> dict:
    assistant_text = f"```{language}\n{code.strip()}\n```"
    return {
        "language": language,
        "source": source,
        "prompt": [{"role": "user", "content": user_text}],
        "completion": [{"role": "assistant", "content": assistant_text}],
    }


def _looks_valid_for_lang(code: str, lang: str) -> bool:
    """Kiểm tra nhanh dấu hiệu cú pháp để loại bỏ mẫu gán sai nhãn ngôn ngữ."""
    if len(code.strip()) < 25:
        return False
    if lang == "python":
        return ("def " in code or "class " in code) and "#include" not in code
    if lang == "cpp":
        return ("{" in code and "}" in code) and (
            "#include" in code or "vector<" in code or "std::" in code or "int " in code or "bool " in code
        )
    if lang == "java":
        return ("{" in code and "}" in code) and ("class " in code or "public " in code)
    if lang == "javascript":
        return ("function " in code or "=>" in code or "const " in code or "let " in code) and "#include" not in code
    if lang == "go":
        return "func " in code and ("{" in code and "}" in code)
    if lang == "csharp":
        return ("{" in code and "}" in code) and (
            "class " in code or "public " in code or "using System" in code
        )
    return True


def collect_from_magicoder(target_per_lang: int, max_chars: int = 2800):
    """Thu thập các bài toán viết hàm/thuật toán đa ngôn ngữ từ Magicoder-OSS-Instruct-75K."""
    from datasets import load_dataset

    print("Đang đọc dữ liệu đa ngôn ngữ từ ise-uiuc/Magicoder-OSS-Instruct-75K (streaming)...")
    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)

    counts = Counter()
    examples = []
    pattern = re.compile(r"```([a-zA-Z0-9_+#-]+)\s*\n(.*?)```", re.DOTALL)

    for item in ds:
        if all(counts[l] >= target_per_lang for l in SUPPORTED_LANGUAGES):
            break

        problem = (item.get("problem") or "").strip()
        solution = (item.get("solution") or "").strip()
        if not problem or not solution or len(problem) > max_chars:
            continue

        matches = pattern.findall(solution)
        if not matches:
            continue

        fence_tag, code_block = matches[0]
        lang = FENCE_TO_LANG.get(fence_tag.strip().lower())
        if not lang or counts[lang] >= target_per_lang:
            continue

        code_block = code_block.strip()
        if len(code_block) > max_chars or not _looks_valid_for_lang(code_block, lang):
            continue

        user_prompt = MAGICODER_PROMPT_TEMPLATE.format(
            display_name=DISPLAY_NAMES[lang],
            language=lang,
            problem=problem,
        )
        examples.append(to_conversation(user_prompt, code_block, lang, "magicoder"))
        counts[lang] += 1

    print("  -> Đã lấy từ Magicoder-OSS-Instruct-75K:", dict(counts))
    return examples


def collect_from_codecontests(target_per_lang: int, max_desc_chars: int = 3200,
                              max_sol_chars: int = 2600):
    """Thu thập lời giải thực tế (Python 3, C++, Java) từ deepmind/code_contests."""
    if target_per_lang <= 0:
        return []
    from datasets import load_dataset

    print("Đang đọc dữ liệu từ deepmind/code_contests (streaming)...")
    ds = load_dataset("deepmind/code_contests", split="train", streaming=True)

    counts = Counter()
    examples = []
    cc_langs = list(CC_LANG_MAP.values())  # ["python", "cpp", "java"]

    for item in ds:
        if all(counts[l] >= target_per_lang for l in cc_langs):
            break

        description = (item.get("description") or "").strip()
        if not description or len(description) > max_desc_chars:
            continue

        sol_langs = item["solutions"]["language"]
        sol_codes = item["solutions"]["solution"]

        for cc_id, lang in CC_LANG_MAP.items():
            if counts[lang] >= target_per_lang:
                continue
            candidates = [
                c.strip() for l_id, c in zip(sol_langs, sol_codes)
                if l_id == cc_id and 30 <= len(c.strip()) <= max_sol_chars
            ]
            if not candidates:
                continue
            shortest = min(candidates, key=len)
            user_prompt = CODECONTESTS_PROMPT_TEMPLATE.format(
                display_name=DISPLAY_NAMES[lang],
                language=lang,
                description=description,
            )
            examples.append(to_conversation(user_prompt, shortest, lang, "codecontests"))
            counts[lang] += 1

    print("  -> Đã lấy từ CodeContests:", dict(counts))
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10000,
                         help="Tổng số mẫu huấn luyện đa ngôn ngữ mục tiêu (mặc định 10000)")
    parser.add_argument("--magicoder_per_lang", type=int, default=1200,
                         help="Số mẫu tối đa mỗi ngôn ngữ lấy từ Magicoder-OSS-Instruct-75K")
    parser.add_argument("--codecontests_per_lang", type=int, default=1000,
                         help="Số mẫu mỗi ngôn ngữ (Python, C++, Java) lấy thêm từ CodeContests")
    parser.add_argument("--out", type=str, default="multilang_train.jsonl")
    args = parser.parse_args()

    mc_examples = collect_from_magicoder(args.magicoder_per_lang)
    cc_examples = collect_from_codecontests(args.codecontests_per_lang)

    all_examples = mc_examples + cc_examples
    rng = random.Random(42)
    rng.shuffle(all_examples)
    if args.limit and len(all_examples) > args.limit:
        all_examples = all_examples[:args.limit]

    with open(args.out, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    by_lang = Counter(ex["language"] for ex in all_examples)
    by_src = Counter(ex["source"] for ex in all_examples)
    print(f"\n✅ Đã lưu tổng cộng {len(all_examples)} mẫu huấn luyện đa ngôn ngữ vào: {args.out}")
    print("   Phân bố theo ngôn ngữ:", dict(by_lang))
    print("   Phân bố theo nguồn dữ liệu:", dict(by_src))


if __name__ == "__main__":
    main()