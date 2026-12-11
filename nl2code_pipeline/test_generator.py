"""
Sinh bộ kiểm thử (unit test) tự động theo đúng ngôn ngữ lập trình mục tiêu
(Python, C++, Java, JavaScript, Go, C#) từ đặc tả bài toán.
"""

import json
from . import config, code_generator, llm_client

TEST_TEMPLATES_BY_LANG = {
    "python": """\
Hãy sinh mã kiểm thử Python sử dụng `assert` gọi hàm `{function_name}`:
def check({function_name}):
    assert {function_name}(...) == ...
check({function_name})
""",
    "cpp": """\
Hãy sinh hàm `main()` C++ sử dụng `#include <cassert>` và `assert(...)` để kiểm thử hàm `{function_name}`:
#undef NDEBUG
#include <cassert>
int main() {{
    assert({function_name}(...) == ...);
    return 0;
}}
""",
    "java": """\
Hãy sinh class `Main` trong Java gọi phương thức `{function_name}` của `Solution` và ném `AssertionError` nếu kết quả sai:
public class Main {{
    public static void main(String[] args) {{
        Solution s = new Solution();
        if (!(s.{function_name}(...).equals(...))) throw new AssertionError("Test failed");
    }}
}}
""",
    "javascript": """\
Hãy sinh mã kiểm thử JavaScript (Node.js) dùng `console.assert` để kiểm thử hàm `{function_name}`:
console.assert(JSON.stringify({function_name}(...)) === JSON.stringify(...), "Test 1 failed");
""",
    "go": """\
Hãy sinh hàm kiểm thử Go `func TestSolution(t *testing.T)` kiểm thử hàm `{function_name}`:
func TestSolution(t *testing.T) {{
    if got := {function_name}(...); got != ... {{
        t.Fatalf("unexpected: %v", got)
    }}
}}
""",
    "csharp": """\
Hãy sinh phương thức `Main` trong C# nằm trong `class Problem` dùng `Debug.Assert` để kiểm thử `{function_name}`:
    }}
    public static void Main(string[] args) {{
        Debug.Assert({function_name}(...) == ...);
    }}
}}
""",
}

TEST_GEN_PROMPT = """\
Cho đặc tả bài toán lập trình sau (JSON) cho ngôn ngữ **{display_name}** (`{language}`):
{spec_json}

{lang_test_instruction}

Yêu cầu:
- Bao gồm các ví dụ trong đặc tả và ít nhất 2 trường hợp biên (edge cases).
- KHÔNG cài đặt lại hàm `{function_name}`, chỉ viết phần test gọi hàm đó.
- Chỉ trả về mã nguồn {display_name} thuần, không giải thích.
"""


def generate_tests(spec: dict, language: str = None) -> str:
    lang = config.normalize_language(language or spec.get("language", "python"))
    info = config.LANGUAGE_INFO[lang]
    fn_name = spec.get("function_name", "solve")

    prompt = TEST_GEN_PROMPT.format(
        display_name=info["display_name"],
        language=lang,
        spec_json=json.dumps(spec, ensure_ascii=False, indent=2),
        lang_test_instruction=TEST_TEMPLATES_BY_LANG[lang].format(function_name=fn_name),
        function_name=fn_name,
    )
    raw = llm_client.generate_text(prompt, temperature=0.1, max_tokens=800)
    return code_generator.extract_clean_code(raw, language=lang, keep_main=True)