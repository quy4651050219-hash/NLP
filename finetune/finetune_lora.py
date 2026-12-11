"""
Fine-tune LoRA cho mô hình Qwen/Qwen2.5-Coder-3B-Instruct trên tập dữ liệu
ĐA NGÔN NGỮ (Python, C++, Java, JavaScript, Go, C#) đã chuẩn bị bởi
prepare_multilang_data.py.

Đặc điểm kỹ thuật:
  - Dùng định dạng hội thoại (prompt-completion conversational) để khớp 100%
    với chat template của Qwen khi suy luận.
  - Cấu hình Regularized LoRA chống hiện tượng quên thảm khốc (Catastrophic Forgetting)
    trên mô hình 3B Instruct:
      + learning_rate = 5e-5, cosine scheduler
      + lora_r = 16, lora_alpha = 16 (alpha/r = 1.0), lora_dropout = 0.1
      + target_modules = q_proj,k_proj,v_proj,o_proj
      + neftune_noise_alpha = 5.0
  - Tự động đồng bộ checkpoint định kỳ lên Hugging Face Hub (thư mục `last-checkpoint`)
    và tự động phục hồi (resume) nếu phiên Google Colab bị ngắt giữa chừng.
"""

import argparse
import csv
import json
import os


def load_training_dataset(train_file):
    from datasets import Dataset

    if not os.path.exists(train_file):
        raise SystemExit(
            f"Không tìm thấy file dữ liệu huấn luyện: {train_file} — hãy chạy mục 5 "
            "(prepare_multilang_data.py) thành công trước."
        )
    records = []
    with open(train_file, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            records.append({
                "prompt": row["prompt"],
                "completion": row["completion"],
            })
    return Dataset.from_list(records)


def try_resume_from_hub(
    hf_repo_id, hf_token, local_resume_dir,
    base_model=None, lora_r=None, lora_alpha=None, target_modules=None,
    force_fresh=False,
):
    if not hf_repo_id or force_fresh:
        if force_fresh:
            print("🔄 Đang bật --force_fresh: bỏ qua checkpoint cũ trên Hugging Face, "
                  "huấn luyện lại từ đầu.")
        return None

    from huggingface_hub import snapshot_download

    try:
        path = snapshot_download(
            repo_id=hf_repo_id,
            token=hf_token or None,
            allow_patterns=["last-checkpoint/*"],
            local_dir=local_resume_dir,
        )
        checkpoint_path = os.path.join(path, "last-checkpoint")
        trainer_state_file = os.path.join(checkpoint_path, "trainer_state.json")
        if os.path.isdir(checkpoint_path) and os.path.exists(trainer_state_file):
            adapter_cfg = os.path.join(checkpoint_path, "adapter_config.json")
            if os.path.exists(adapter_cfg):
                with open(adapter_cfg, encoding="utf-8") as f:
                    cfg = json.load(f)
                old_base = cfg.get("base_model_name_or_path", "")
                old_r = cfg.get("r")
                old_alpha = cfg.get("lora_alpha")
                old_mods = set(cfg.get("target_modules") or [])

                if base_model and old_base and old_base != base_model:
                    print(f"⚠️ Checkpoint cũ trên HF được train từ model '{old_base}' "
                          f"!= '{base_model}' — bỏ qua, train lại từ đầu.")
                    return None
                if (lora_r and old_r != lora_r) or (lora_alpha and old_alpha != lora_alpha):
                    print(f"⚠️ Checkpoint cũ trên HF có (r={old_r}, alpha={old_alpha}) "
                          f"!= cấu hình mới (r={lora_r}, alpha={lora_alpha}) — bỏ qua, "
                          f"train lại từ đầu.")
                    return None
                if target_modules and old_mods and old_mods != set(target_modules):
                    print(f"⚠️ Checkpoint cũ trên HF có target_modules={sorted(old_mods)} "
                          f"!= {sorted(target_modules)} — bỏ qua, train lại từ đầu.")
                    return None

            with open(trainer_state_file, encoding="utf-8") as f:
                st = json.load(f)
            global_step = st.get("global_step", 0)
            max_steps = st.get("max_steps", 0)
            if max_steps and global_step >= max_steps:
                print(f"⚠️ Checkpoint cũ trên HF đã hoàn tất ({global_step}/{max_steps} bước). "
                      f"Bỏ qua để huấn luyện lượt mới.")
                return None

            print(f"✅ Tìm thấy checkpoint tương thích trên Hugging Face ({hf_repo_id}, "
                  f"step {global_step}/{max_steps}) — sẽ TIẾP TỤC huấn luyện từ đây.")
            return checkpoint_path
    except Exception as e:
        print(f"Chưa có checkpoint cũ trên Hugging Face (bình thường ở lần chạy đầu tiên): {e}")

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, default="multilang_train.jsonl")
    parser.add_argument("--base_model", type=str,
                         default=os.getenv("NL2CODE_LOCAL_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct"))
    parser.add_argument("--output_dir", type=str, default="./lora-adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--hf_repo_id", type=str, default=os.getenv("HF_REPO_ID", ""))
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKENNN", ""))
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--force_fresh", action="store_true")
    parser.add_argument("--loss_log_out", type=str, default="training_loss_log.csv")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig

    if args.hf_repo_id and not args.hf_token:
        raise SystemExit(
            "Đã truyền --hf_repo_id nhưng thiếu --hf_token (hoặc biến môi trường HF_TOKENNN). "
            "Cần token quyền Write trong Google Colab Secrets với tên HF_TOKENNN."
        )

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    resume_checkpoint = try_resume_from_hub(
        args.hf_repo_id, args.hf_token,
        local_resume_dir=args.output_dir + "-resume-tmp",
        base_model=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        force_fresh=args.force_fresh,
    )

    print(f"Nạp model nền: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=args.hf_token or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        token=args.hf_token or None,
    )

    dataset = load_training_dataset(args.train_file)
    print(f"Số ví dụ huấn luyện đa ngôn ngữ: {len(dataset)}")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        neftune_noise_alpha=5.0,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[],
        max_length=768,
        push_to_hub=bool(args.hf_repo_id),
        hub_model_id=args.hf_repo_id or None,
        hub_token=args.hf_token or None,
        hub_strategy="checkpoint",
        hub_private_repo=args.private,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    if resume_checkpoint:
        print(f"Tiếp tục huấn luyện từ checkpoint: {resume_checkpoint}")
    else:
        print("Bắt đầu huấn luyện LoRA đa ngôn ngữ từ đầu...")
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    trainer.save_model(args.output_dir)
    print(f"Đã lưu adapter LoRA đa ngôn ngữ vào: {args.output_dir}")
    if args.hf_repo_id:
        print(f"Checkpoint cũng đã được đồng bộ lên: https://huggingface.co/{args.hf_repo_id}")

    log_rows = [
        {"step": entry.get("step"), "epoch": entry.get("epoch"), "loss": entry.get("loss")}
        for entry in trainer.state.log_history
        if "loss" in entry
    ]
    with open(args.loss_log_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss"])
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Đã lưu lịch sử loss ({len(log_rows)} điểm) vào: {args.loss_log_out}")


if __name__ == "__main__":
    main()
