# 🌐 Multilingual NL2Code — Sinh mã lập trình đa ngôn ngữ từ ngôn ngữ tự nhiên

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/quy4651050219-hash/NLP/blob/main/nlp.ipynb)
[![Hugging Face Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-qwen25--coder--multilang--lora-blue)](https://huggingface.co/quy223/qwen25-coder-multilang-lora)

**Học phần:** Thực hành Trí tuệ Nhân tạo — Khoa Công nghệ Thông tin, Trường Đại học Quy Nhơn  
**Sinh viên thực hiện:** Nguyễn Xuân Quy (`4651050219` – Lớp CNTT 46A)  
**Giảng viên hướng dẫn:** ThS. Lê Quang Hùng

---

## 📌 Giới thiệu hệ thống
Hệ thống sinh mã lập trình tự động từ yêu cầu ngôn ngữ tự nhiên (Tiếng Việt / Tiếng Anh) hỗ trợ **6 ngôn ngữ lập trình**: **Python, C++, Java, JavaScript (Node.js), Go, C#**, chạy hoàn toàn cục bộ trên GPU miễn phí (Google Colab Tesla T4):
- **Mô hình nền:** `Qwen/Qwen2.5-Coder-3B-Instruct`
- **Phương pháp tinh chỉnh:** Regularized LoRA (`r=16, alpha=16`, 4 lớp Attention `q/k/v/o_proj`, `lr=5e-5` cosine, 3 epochs) kết hợp chính quy hóa nhiễu nhúng **NEFTune (`alpha=5.0`)**.
- **Dữ liệu huấn luyện (9.028 mẫu hội thoại):** Lai ghép `ise-uiuc/Magicoder-OSS-Instruct-75K` (6.028 mẫu) và `deepmind/code_contests` (3.000 mẫu).
- **Kiến trúc thực thi:** Pipeline 5 bước tích hợp **Sandbox biên dịch cô lập 6 ngôn ngữ** (`python3`, `g++`, `javac/java`, `node`, `go test`, `mcs/mono`) và vòng lặp tự sửa lỗi (**Self-Debugging**).

---

## 📂 Cấu trúc kho lưu trữ
- [`nlp.ipynb`](./nlp.ipynb) / [`NL2Code_Multilang_Colab.ipynb`](./NL2Code_Multilang_Colab.ipynb): Toàn bộ Notebook thực nghiệm, huấn luyện, đánh giá 968 bài toán chuẩn, biểu đồ kết quả và giao diện Web Gradio *(có thể bấm nút **Open in Colab** ở đầu trang để mở trực tiếp)*.
- [`nl2code_pipeline/`](./nl2code_pipeline): Gói mã nguồn kiến trúc Pipeline suy luận, trích xuất đặc tả JSON, tự sinh Unit Test và Sandbox ghép mã / biên dịch cô lập 6 ngôn ngữ.
- [`finetune/`](./finetune): Gói mã nguồn chuẩn bị dữ liệu đa ngôn ngữ, huấn luyện Regularized LoRA + NEFTune, đánh giá benchmark 6 ngôn ngữ, vẽ biểu đồ và giao diện Web Gradio (`ui_gradio.py`).
- `adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, `checkpoint-1614/`: Trọng số Adapter LoRA đa ngôn ngữ đã huấn luyện hoàn chỉnh (1.614 bước / 3 epochs).

---

## 📊 Kết quả đánh giá `pass@1` trên 968 bài toán chuẩn (6 ngôn ngữ)

| Ngôn ngữ | Bộ dữ liệu đánh giá | Số bài | Model Gốc (`pass@1`) | Model Đã Fine-tune LoRA (`pass@1`) | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Python** | `bigcode/humanevalpack` | 164 | 88,4% (145/164) | **87,2%** (143/164) | -1,2% |
| **C++** | `bigcode/humanevalpack` | 164 | 78,7% (129/164) | **76,2%** (125/164) | -2,4% |
| **Java** | `bigcode/humanevalpack` | 164 | 82,9% (136/164) | **84,8%** (139/164) | **+1,8%** |
| **JavaScript** | `bigcode/humanevalpack` | 164 | 80,5% (132/164) | **81,1%** (133/164) | **+0,6%** |
| **Go** | `nuprl/MultiPL-E` | 154 | 64,9% (100/154) | **74,7%** (115/154) | **+9,7%** |
| **C#** | `nuprl/MultiPL-E` | 158 | 58,9% (93/158) | **55,7%** (88/158) | -3,2% |
| **TRUNG BÌNH** | **6 ngôn ngữ** | **968** | **75,9% (735/968)** | **76,8% (743/968)** | **+0,8%** |
