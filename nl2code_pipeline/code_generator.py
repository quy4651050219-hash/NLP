"""
Mô hình sinh mã lập trình ĐA NGÔN NGỮ (Python, C++, Java, JavaScript, Go, C#)
từ yêu cầu ngôn ngữ tự nhiên + ngôn ngữ mục tiêu.
Hỗ trợ cả 2 chế độ:
  1. Sinh hàm/lớp theo đặc tả hoặc chữ ký hàm (dùng cho Pipeline tự kiểm thử & Benchmark MultiPL-E / HumanEvalPack).
  2. Sinh chương trình hoàn chỉnh đọc/ghi tự do theo yêu cầu ngôn ngữ tự nhiên bất kỳ.
"""

import json
import re
from . import config, llm_client

LANG_SYSTEM_PROMPTS = {
    "python": (
        "You are an expert Python 3 programmer. Write clean, correct, self-contained Python 3 code. "
        "When asked to implement a function, return the result via `return` and never read from stdin "
        "(`input()` / `sys.stdin`). Output only valid Python code inside a ```python code block."
    ),
    "cpp": (
        "You are an expert C++17 programmer. Write clean, correct, self-contained C++17 code using standard STL headers. "
        "When asked to implement a function, do NOT include `int main()` and do NOT read from `cin`. "
        "Output only valid C++ code inside a ```cpp code block."
    ),
    "java": (
        "You are an expert Java programmer. Write clean, correct Java code using standard library (`java.util.*`, `java.math.*`). "
        "When asked to implement a method in `class Solution`, do NOT include `public class Main` or `public static void main`. "
        "Output only valid Java code inside a ```java code block."
    ),
    "javascript": (
        "You are an expert JavaScript (Node.js) programmer. Write clean, correct ES6+ JavaScript code. "
        "When asked to implement a function, return the result directly and do NOT read from stdin. "
        "Output only valid JavaScript code inside a ```javascript code block."
    ),
    "go": (
        "You are an expert Go (Golang) programmer. Write clean, correct Go code using only standard library packages. "
        "Only import packages that you actually use in the function body. When asked to implement a function, "
        "do NOT include `func main()`. Output only valid Go code inside a ```go code block."
    ),
    "csharp": (
        "You are an expert C# programmer. Write clean, correct C# code using standard .NET namespaces (`System`, `System.Collections.Generic`, `System.Linq`). "
        "When asked to implement a static method in `class Problem`, do NOT include `public static void Main`. "
        "Output only valid C# code inside a ```csharp code block."
    ),
}

LANG_FORMAT_GUIDANCE = {
    "python": "Viết hàm Python 3 đầy đủ (kèm `from typing import ...` nếu cần). Trả kết quả qua `return`, KHÔNG dùng `input()`.",
    "cpp": "Viết hàm C++17 đầy đủ (kèm `#include` cần thiết và `using namespace std;`). KHÔNG viết hàm `int main()`.",
    "java": "Viết `class Solution` chứa phương thức yêu cầu (kèm `import java.util.*;` nếu cần). KHÔNG viết `public class Main` hay hàm `main`.",
    "javascript": "Viết hàm JavaScript (Node.js) đầy đủ đúng tên hàm/biến trong yêu cầu. Trả kết quả qua `return`.",
    "go": "Viết hàm Go đầy đủ theo đúng chữ ký yêu cầu. Lưu ý Go cấm import thư viện không sử dụng. KHÔNG viết `func main()`.",
    "csharp": "Viết `class Problem` chứa phương thức `public static` theo đúng chữ ký yêu cầu. KHÔNG viết hàm `Main`.",
}

BENCHMARK_PROMPT_TEMPLATE = """\
[Ngôn ngữ yêu cầu: {display_name}]
Hãy hoàn thành cài đặt mã nguồn bằng ngôn ngữ **{display_name}** cho bài toán dưới đây.

Đề bài & Chữ ký hàm:
```{fence_tag}
{problem_prompt}
```

Yêu cầu BẮT BUỘC:
- Ngôn ngữ lập trình: **{display_name}** (`{language}`).
- {lang_guidance}
- Giữ nguyên chính xác tên hàm/phương thức `{function_name}` và kiểu dữ liệu tham số/trả về như trong chữ ký hàm.
- Chỉ trả về mã nguồn **{display_name}** đặt trong khối ```{fence_tag} ... ```, không giải thích dài dòng.
{feedback_block}
"""

SPEC_PROMPT_TEMPLATE = """\
[Ngôn ngữ yêu cầu: {display_name}]
Hãy viết mã nguồn bằng ngôn ngữ **{display_name}** dựa trên đặc tả bài toán sau:
{spec_json}

Yêu cầu BẮT BUỘC:
- Ngôn ngữ lập trình: **{display_name}** (`{language}`).
- Tên hàm/phương thức PHẢI là: `{function_name}`
- {lang_guidance}
- Xử lý đầy đủ các trường hợp biên theo đặc tả.
- Chỉ trả về mã nguồn **{display_name}** đặt trong khối ```{fence_tag} ... ```, không thêm lời giải thích.
{feedback_block}
"""

STANDALONE_PROMPT_TEMPLATE = """\
[Ngôn ngữ yêu cầu: {display_name}]
Hãy viết chương trình hoặc hàm bằng ngôn ngữ lập trình **{display_name}** giải quyết yêu cầu bài toán sau:

\"\"\"{nl_description}\"\"\"

Yêu cầu:
- Viết hoàn toàn bằng ngôn ngữ **{display_name}** (`{language}`), đúng cú pháp, chuẩn mực, rõ ràng và tự chứa.
- Chỉ trả về mã nguồn **{display_name}** đặt trong khối ```{fence_tag} ... ```.
"""

FEEDBACK_TEMPLATE = """
Lưu ý: ở lần sinh mã trước, khi biên dịch/chạy kiểm thử trong sandbox **{display_name}** đã xảy ra lỗi sau:
\"\"\"
{error_log}
\"\"\"
Hãy sửa triệt để lỗi biên dịch / logic trên và trả về mã nguồn **{display_name}** hoàn chỉnh đã sửa.
"""


def generate_code(spec: dict, language: str = None, error_feedback: str = "",
                  temperature: float = 0.2) -> str:
    lang = config.normalize_language(language or spec.get("language", "python"))
    info = config.LANGUAGE_INFO[lang]
    fn_name = spec.get("function_name", "solve")
    fence_tag = info["fence_tags"][0]

    feedback_block = (
        FEEDBACK_TEMPLATE.format(error_log=error_feedback[:1500], display_name=info["display_name"])
        if error_feedback else ""
    )

    if spec.get("raw_benchmark_prompt"):
        prompt = BENCHMARK_PROMPT_TEMPLATE.format(
            display_name=info["display_name"],
            language=lang,
            fence_tag=fence_tag,
            problem_prompt=spec["raw_benchmark_prompt"].strip(),
            lang_guidance=LANG_FORMAT_GUIDANCE[lang],
            function_name=fn_name,
            feedback_block=feedback_block,
        )
    else:
        prompt = SPEC_PROMPT_TEMPLATE.format(
            display_name=info["display_name"],
            language=lang,
            fence_tag=fence_tag,
            spec_json=json.dumps(spec, ensure_ascii=False, indent=2),
            function_name=fn_name,
            lang_guidance=LANG_FORMAT_GUIDANCE[lang],
            feedback_block=feedback_block,
        )

    raw = llm_client.generate_text(
        prompt,
        system=LANG_SYSTEM_PROMPTS[lang],
        temperature=temperature,
        max_tokens=1024,
    )
    return extract_clean_code(raw, language=lang, entry_point=fn_name, keep_main=False)


def generate_standalone_program(nl_description: str, language: str = "python",
                                temperature: float = 0.2) -> str:
    """Sinh chương trình hoàn chỉnh theo yêu cầu ngôn ngữ tự nhiên + ngôn ngữ đích bất kỳ."""
    lang = config.normalize_language(language)
    info = config.LANGUAGE_INFO[lang]
    prompt = STANDALONE_PROMPT_TEMPLATE.format(
        display_name=info["display_name"],
        language=lang,
        fence_tag=info["fence_tags"][0],
        nl_description=nl_description.strip(),
    )
    system = (
        f"You are an expert {info['display_name']} programmer. Write complete, runnable, "
        f"well-structured {info['display_name']} code that directly solves the user's problem. "
        f"Output only {info['display_name']} code inside a ```{info['fence_tags'][0]} block."
    )
    raw = llm_client.generate_text(prompt, system=system, temperature=temperature, max_tokens=1024)
    return extract_clean_code(raw, language=lang, keep_main=True)


def generate_candidates(spec: dict, n: int, language: str = None, error_feedback: str = "") -> list:
    candidates = []
    for i in range(n):
        temp = 0.0 if i == 0 else 0.35
        code = generate_code(spec, language=language, error_feedback=error_feedback, temperature=temp)
        candidates.append(code)
    return candidates


def extract_clean_code(text: str, language: str = "python", entry_point: str = "",
                       keep_main: bool = False) -> str:
    """
    Trích xuất mã nguồn sạch từ phản hồi của LLM cho cả 6 ngôn ngữ:
      1. Ưu tiên khối ```<lang> ... ``` chứa entry_point (hoặc khối code đầu tiên).
      2. Nếu không có fence đóng (do chạm max_tokens) hoặc không có fence, cắt bỏ lời dẫn.
      3. Nếu keep_main=False (đang chấm hàm bằng unit test), loại bỏ hàm main/test tự sinh ở cuối
         để không xung đột với hàm main của bộ test trong sandbox.
    """
    lang = config.normalize_language(language)
    text = text.strip()

    # 1. Tìm tất cả các khối ```...``` hoàn chỉnh
    fenced_blocks = re.findall(r"```[a-zA-Z0-9_+#-]*\s*\n(.*?)```", text, re.DOTALL)
    if fenced_blocks:
        chosen = fenced_blocks[0]
        if entry_point:
            for blk in fenced_blocks:
                if entry_point in blk:
                    chosen = blk
                    break
        text = chosen.strip()
    elif "```" in text:
        # Trường hợp có mở ``` nhưng chưa kịp đóng ```
        parts = re.split(r"```[a-zA-Z0-9_+#-]*\s*\n", text, maxsplit=1)
        if len(parts) > 1:
            text = parts[1].split("```")[0].strip()

    # 2. Cắt bỏ dòng lời dẫn văn bản thường ở đầu nếu model không dùng markdown fence
    lines = text.split("\n")
    code_starters = {
        "python": ("def ", "from ", "import ", "class ", "@", "#"),
        "cpp": ("#include", "using ", "bool ", "int ", "long ", "double ", "float ", "string ", "vector<", "auto ", "void ", "class ", "struct ", "//", "/*"),
        "java": ("import ", "package ", "class ", "public ", "private ", "protected ", "//", "/*"),
        "javascript": ("function ", "const ", "let ", "var ", "class ", "//", "/*"),
        "go": ("package ", "import ", "func ", "type ", "var ", "const ", "//", "/*"),
        "csharp": ("using ", "namespace ", "class ", "public ", "private ", "static ", "//", "/*"),
    }
    starters = code_starters.get(lang, ())
    for idx, line in enumerate(lines):
        s = line.lstrip()
        if s.startswith(starters):
            text = "\n".join(lines[idx:]).strip()
            break

    # 3. Loại bỏ đoạn main() / test chạy thử ở cuối khi đang sinh hàm cho bộ test
    if not keep_main:
        if lang == "python":
            m = re.search(r"^if\s+__name__\s*==\s*['\"]__main__['\"]\s*:", text, re.MULTILINE)
            if m:
                text = text[:m.start()].rstrip()
        elif lang == "cpp":
            m = re.search(r"\bint\s+main\s*\(", text)
            if m:
                text = text[:m.start()].rstrip()
        elif lang == "java":
            m = re.search(r"\bpublic\s+class\s+Main\b", text)
            if m:
                text = text[:m.start()].rstrip()
        elif lang == "go":
            m = re.search(r"\bfunc\s+main\s*\(\s*\)", text)
            if m:
                text = text[:m.start()].rstrip()

    return text.strip()