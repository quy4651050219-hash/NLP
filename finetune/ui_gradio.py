"""
Giao diện web tương tác (Gradio) cho hệ thống Sinh mã Lập trình ĐA NGÔN NGỮ từ Ngôn ngữ Tự nhiên.

Hỗ trợ 6 ngôn ngữ lập trình:
  - Python, C++, Java, JavaScript (Node.js), Go, C#

Tính năng:
  1. Người dùng nhập yêu cầu bài toán bằng ngôn ngữ tự nhiên (tiếng Việt hoặc tiếng Anh)
     và CHỌN NGÔN NGỮ LẬP TRÌNH MỤC TIÊU.
  2. Hỗ trợ 2 chế độ sinh mã:
     - Chế độ "Pipeline Tự kiểm thử & Sửa lỗi (Self-Debugging)": tự trích xuất đặc tả,
       tự sinh unit test ở ngôn ngữ đích, sinh code, biên dịch & chạy thử trong sandbox,
       nếu lỗi thì tự sửa lại.
     - Chế độ "Sinh nhanh chương trình / hàm hoàn chỉnh (Direct Generation)": sinh trực tiếp
       chương trình hoặc hàm ở ngôn ngữ đích.
  3. Tích hợp Sandbox thực thi trực tiếp cho cả 6 ngôn ngữ ngay trên giao diện:
     - Chạy kiểm thử bằng các câu lệnh Assert (Unit Test)
     - Hoặc chạy chương trình với dữ liệu đầu vào `stdin` tùy chọn.
"""

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from nl2code_pipeline import config, code_generator, pipeline, sandbox_executor

BASE_MODEL_DEFAULT = (
    os.getenv("LOCAL_BASE_MODEL")
    or os.getenv("NL2CODE_LOCAL_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct")
)
LOCAL_ADAPTER_DIR = "./lora-adapter"

_env_adapter = os.getenv("NL2CODE_LOCAL_ADAPTER", "").strip()
if _env_adapter:
    ADAPTER_PATH = _env_adapter
elif os.path.isdir(LOCAL_ADAPTER_DIR) and os.path.exists(
    os.path.join(LOCAL_ADAPTER_DIR, "adapter_config.json")
):
    ADAPTER_PATH = LOCAL_ADAPTER_DIR
else:
    ADAPTER_PATH = os.getenv("HF_REPO_ID", "").strip()

config.LOCAL_MODEL_NAME = BASE_MODEL_DEFAULT

LANG_CHOICES = [
    ("Python", "python"),
    ("C++ (C++17)", "cpp"),
    ("Java", "java"),
    ("JavaScript (Node.js)", "javascript"),
    ("Go (Golang)", "go"),
    ("C# (.NET / Mono)", "csharp"),
]


def on_language_change(lang_key):
    lang = config.normalize_language(lang_key)
    info = config.LANGUAGE_INFO[lang]
    return (
        gr.update(value=info["example_fn"]),
        gr.update(value=info["example_assert"]),
        gr.update(language=info["gradio_lang"]),
    )


def generate_multilang_code(nl_description, language_key, gen_mode, function_name,
                            model_choice, temperature):
    if not nl_description or not nl_description.strip():
        return "⚠️ Vui lòng nhập yêu cầu bài toán bằng ngôn ngữ tự nhiên.", "", ""

    lang = config.normalize_language(language_key)
    disp = config.LANGUAGE_INFO[lang]["display_name"]
    config.LOCAL_ADAPTER_PATH = ADAPTER_PATH if model_choice == "Đã fine-tune Đa ngôn ngữ (LoRA)" else ""

    t0 = time.time()
    try:
        if gen_mode == "Pipeline Tự kiểm thử & Sửa lỗi (Self-Debug)":
            res = pipeline.run_pipeline(nl_description.strip(), language=lang, verbose=True)
            elapsed = time.time() - t0
            status = "✅ Đạt kiểm thử tự động" if res.success else "⚠️ Đã sinh mã (chưa pass hết test tự sinh)"
            info = (
                f"Ngôn ngữ: {disp} | Model: {model_choice} | {status} "
                f"(vòng lặp: {res.iterations_used}/{config.MAX_ITERATIONS}) | Thời gian: {elapsed:.1f}s"
            )
            return info, res.final_code, res.test_code
        else:
            if function_name and function_name.strip():
                spec = {
                    "language": lang,
                    "function_name": function_name.strip(),
                    "description": nl_description.strip(),
                    "params": [],
                    "return_type": "unspecified",
                    "examples": [],
                    "constraints": [],
                }
                code = code_generator.generate_code(spec, language=lang, temperature=temperature)
            else:
                code = code_generator.generate_standalone_program(
                    nl_description.strip(), language=lang, temperature=temperature
                )
            elapsed = time.time() - t0
            info = f"Ngôn ngữ: {disp} | Model: {model_choice} | Thời gian sinh: {elapsed:.1f}s"
            return info, code, config.LANGUAGE_INFO[lang]["example_assert"]
    except Exception:
        return f"❌ Lỗi khi sinh mã [{disp}]:\n{traceback.format_exc()}", "", ""


def run_unit_test_ui(generated_code, test_code, language_key, function_name):
    if not generated_code or not generated_code.strip():
        return "⚠️ Chưa có mã nguồn — vui lòng bấm 'Sinh mã' trước."
    if not test_code or not test_code.strip():
        return "⚠️ Vui lòng nhập mã kiểm thử (assert)."

    lang = config.normalize_language(language_key)
    disp = config.LANGUAGE_INFO[lang]["display_name"]
    fn_name = (function_name or "").strip() or config.LANGUAGE_INFO[lang]["example_fn"]

    res = sandbox_executor.run_in_sandbox(
        generated_code, test_code, language=lang, entry_point=fn_name
    )
    if res["pass_rate"] >= 1.0 and not res["crashed"]:
        return f"✅ PASS [{disp}] — Biên dịch & vượt qua toàn bộ kiểm thử thành công!"
    return f"❌ FAIL [{disp} - stage: {res['stage']}]\n\n{res['crash_log']}"


def run_standalone_ui(generated_code, language_key, stdin_data):
    if not generated_code or not generated_code.strip():
        return "⚠️ Chưa có mã nguồn để chạy hãy nhập mã nguồn."
    lang = config.normalize_language(language_key)
    disp = config.LANGUAGE_INFO[lang]["display_name"]
    res = sandbox_executor.run_standalone_code(generated_code, language=lang, stdin_data=stdin_data or "")
    if res["ok"]:
        return f"✅ Chạy thành công kết quả đầu vào [{disp}]:\n{res['log']}"
    return f"❌ Lỗi [{disp} - {res['stage']}]:\n{res['log']}"


with gr.Blocks(title="Multilingual NL2Code — Sinh mã đa ngôn ngữ từ ngôn ngữ tự nhiên") as demo:
    gr.Markdown(
        "# 🌐 Multilingual NL2Code — Sinh mã lập trình đa ngôn ngữ từ ngôn ngữ tự nhiên\n"
        "Nhập yêu cầu bài toán bằng **ngôn ngữ tự nhiên** (tiếng Việt hoặc tiếng Anh) và chọn **ngôn ngữ lập trình mục tiêu** "
        "(**Python, C++, Java, JavaScript, Go, C#**). Hệ thống chạy model cục bộ trên GPU Google Colab kèm Sandbox biên dịch thực tế."
    )

    with gr.Row():
        with gr.Column(scale=1):
            language_selector = gr.Dropdown(
                choices=LANG_CHOICES,
                value="python",
                label="1. Chọn ngôn ngữ lập trình mục tiêu",
            )
            description = gr.Textbox(
                label="2. Yêu cầu bài toán bằng ngôn ngữ tự nhiên (Tiếng Việt / Tiếng Anh)",
                placeholder="Ví dụ: Viết hàm kiểm tra một số nguyên n có phải là số nguyên tố hay không.",
                lines=4,
            )
            function_name = gr.Textbox(
                label="Tên hàm / phương thức (để trống nếu muốn sinh chương trình hoàn chỉnh đọc stdin)",
                value="is_prime",
            )
            gen_mode = gr.Radio(
                [
                    "Sinh nhanh (Direct Generation)",
                    "Pipeline Tự kiểm thử & Sửa lỗi (Self-Debug)",
                ],
                value="Sinh nhanh (Direct Generation)",
                label="Chế độ sinh mã",
            )
            model_choice = gr.Radio(
                ["Đã fine-tune Đa ngôn ngữ (LoRA)", "Gốc (chưa fine-tune)"],
                value="Đã fine-tune Đa ngôn ngữ (LoRA)" if ADAPTER_PATH else "Gốc (chưa fine-tune)",
                label="Phiên bản mô hình",
            )
            temperature = gr.Slider(0.0, 0.8, value=0.1, step=0.05, label="Temperature")
            gen_btn = gr.Button("🚀 Sinh mã theo ngôn ngữ đã chọn", variant="primary")

        with gr.Column(scale=1):
            info_box = gr.Textbox(label="Trạng thái & Thời gian", interactive=False)
            code_output = gr.Code(label="Mã nguồn sinh ra", language="python", lines=18)

    gr.Markdown("---\n### 🧪 Kiểm thử & Biên dịch thực tế trong Sandbox Đa ngôn ngữ")
    with gr.Tabs():
        with gr.Tab("Kiểm thử hàm bằng Assert (Unit Test)"):
            with gr.Row():
                test_input = gr.Textbox(
                    label="Mã kiểm thử (Assert theo ngôn ngữ đã chọn)",
                    value=config.LANGUAGE_INFO["python"]["example_assert"],
                    lines=5,
                )
                test_output = gr.Textbox(label="Kết quả biên dịch & kiểm thử", lines=5, interactive=False)
            test_btn = gr.Button("🧪 Biên dịch & Chạy Unit Test trong Sandbox")

        with gr.Tab("Chạy chương trình độc lập (với Stdin)"):
            with gr.Row():
                stdin_input = gr.Textbox(
                    label="Dữ liệu đầu vào (stdin) nếu chương trình đọc từ bàn phím",
                    placeholder="Nhập dữ liệu stdin (tùy chọn)...",
                    lines=4,
                )
                stdout_output = gr.Textbox(label="Kết quả đầu ra (stdout / compiler log)", lines=4, interactive=False)
            run_btn = gr.Button("▶️ Biên dịch & Chạy chương trình")

    language_selector.change(
        on_language_change,
        inputs=[language_selector],
        outputs=[function_name, test_input, code_output],
    )
    gen_btn.click(
        generate_multilang_code,
        inputs=[description, language_selector, gen_mode, function_name, model_choice, temperature],
        outputs=[info_box, code_output, test_input],
    )
    test_btn.click(
        run_unit_test_ui,
        inputs=[code_output, test_input, language_selector, function_name],
        outputs=[test_output],
    )
    run_btn.click(
        run_standalone_ui,
        inputs=[code_output, language_selector, stdin_input],
        outputs=[stdout_output],
    )


if __name__ == "__main__":
    demo.launch(share=True)