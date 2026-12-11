"""
Bộ phân tích & trích xuất đặc tả bài toán ĐA NGÔN NGỮ (NL + Target Language -> JSON Spec).

Đầu vào:
  - nl_description: mô tả bài toán bằng ngôn ngữ tự nhiên (tiếng Việt hoặc tiếng Anh)
  - language: ngôn ngữ lập trình mục tiêu (python, cpp, java, javascript, go, csharp)
Đầu ra: JSON đặc tả gồm:
  - language
  - function_name
  - signature_hint (chữ ký hàm chuẩn theo ngôn ngữ đích)
  - description
  - params: [{name, type}]
  - return_type
  - examples: [{input, output}]
  - constraints
"""

import json
import re
from . import config, llm_client

SIGNATURE_CONVENTIONS = {
    "python": "def function_name(param1: type1, ...) -> return_type:",
    "cpp": "return_type function_name(type1 param1, ...)",
    "java": "class Solution { public return_type functionName(type1 param1, ...) { ... } }",
    "javascript": "function functionName(param1, ...) { ... }",
    "go": "func functionName(param1 type1, ...) return_type { ... }",
    "csharp": "class Problem { public static return_type FunctionName(type1 param1, ...) { ... } }",
}

EXTRACT_PROMPT_TEMPLATE = """\
Bạn hãy đọc mô tả bài toán lập trình dưới đây và trích xuất thành một đặc tả JSON
CHUẨN cho ngôn ngữ lập trình mục tiêu là **{display_name}** (`{language}`).
Không thêm giải thích, chỉ trả về JSON hợp lệ theo đúng schema sau:

{{
  "language": "{language}",
  "function_name": "tên hàm/phương thức hợp lệ trong {display_name}",
  "signature_hint": "chữ ký hàm gợi ý theo quy ước: {sig_convention}",
  "description": "mô tả ngắn gọn bài toán",
  "params": [{{"name": "...", "type": "kiểu dữ liệu trong {display_name}"}}],
  "return_type": "kiểu trả về trong {display_name}",
  "examples": [{{"input": "...", "output": "..."}}],
  "constraints": ["..."]
}}

Mô tả bài toán của người dùng:
\"\"\"{nl_description}\"\"\"
"""


def extract_spec(nl_description: str, language: str = "python") -> dict:
    lang = config.normalize_language(language)
    info = config.LANGUAGE_INFO[lang]
    prompt = EXTRACT_PROMPT_TEMPLATE.format(
        nl_description=nl_description,
        language=lang,
        display_name=info["display_name"],
        sig_convention=SIGNATURE_CONVENTIONS[lang],
    )
    raw = llm_client.generate_text(prompt, temperature=0.0, max_tokens=700)
    spec = _safe_parse_json(raw, fallback_desc=nl_description, language=lang)
    spec["language"] = lang
    return spec


def _safe_parse_json(raw: str, fallback_desc: str = "", language: str = "python") -> dict:
    raw = raw.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    json_str = match.group(0) if match else raw
    try:
        data = json.loads(json_str)
        if isinstance(data, dict) and data.get("function_name"):
            return data
    except json.JSONDecodeError:
        pass
    # Fallback an toàn nếu model trả JSON lỗi nhẹ
    default_fn = config.LANGUAGE_INFO[language]["example_fn"]
    return {
        "language": language,
        "function_name": "solve" if language not in ("java", "csharp") else "Solve",
        "signature_hint": SIGNATURE_CONVENTIONS[language],
        "description": fallback_desc,
        "params": [],
        "return_type": "unspecified",
        "examples": [],
        "constraints": [],
    }