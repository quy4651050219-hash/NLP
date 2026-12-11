"""
Lớp bọc (wrapper) gọi model sinh mã — PHIÊN BẢN CHỈ DÙNG MODEL CỤC BỘ TRÊN GPU COLAB.

Model nền (Qwen/Qwen2.5-Coder-3B-Instruct) và adapter LoRA đa ngôn ngữ (nếu có)
được nạp một lần duy nhất và cache lại trong bộ nhớ GPU, giúp chuyển đổi nhanh
giữa model GỐC và model ĐÃ FINE-TUNE mà không phải nạp lại mỗi lần gọi.
"""

from . import config

_MODEL_CACHE = {}


def generate_text(prompt: str, system: str = "", temperature: float = 0.2,
                  max_tokens: int = 1200) -> str:
    """Gửi prompt tới model cục bộ và trả về văn bản sinh ra."""
    return _call_local(prompt, system, temperature, max_tokens)


def _get_local_model_and_tokenizer():
    cache_key = (config.LOCAL_MODEL_NAME, config.LOCAL_ADAPTER_PATH)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Nếu trong cache đã có model khác (vd đổi từ Base sang Fine-tuned trên GPU T4 15GB),
    # giải phóng bớt bản cũ nếu bộ nhớ GPU hạn hẹp để tránh CUDA OOM.
    if _MODEL_CACHE and torch.cuda.is_available():
        _MODEL_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()

    hf_token = config.HF_TOKENNN or None

    print(f"[local_model] Đang nạp model nền: {config.LOCAL_MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(config.LOCAL_MODEL_NAME, token=hf_token)
    use_cuda = config.LOCAL_DEVICE == "cuda" and torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        config.LOCAL_MODEL_NAME,
        dtype=torch.float16 if use_cuda else torch.float32,
        device_map="auto" if use_cuda else None,
        token=hf_token,
    )

    if config.LOCAL_ADAPTER_PATH:
        print(f"[local_model] Đang gắn adapter LoRA: {config.LOCAL_ADAPTER_PATH} ...")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, config.LOCAL_ADAPTER_PATH, token=hf_token)
        model = model.merge_and_unload()
        print("[local_model] Đã gắn adapter — đang dùng model ĐÃ FINE-TUNE ĐA NGÔN NGỮ.")
    else:
        print("[local_model] Không có adapter — đang dùng model GỐC (chưa fine-tune).")

    model.eval()
    _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def _call_local(prompt, system, temperature, max_tokens):
    import torch

    model, tokenizer = _get_local_model_and_tokenizer()

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=min(max_tokens, config.LOCAL_MAX_NEW_TOKENS),
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)