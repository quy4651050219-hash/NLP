"""
Vẽ hai biểu đồ phục vụ báo cáo / tiểu luận:
  (1) Biểu đồ hàm mất mát (loss_curve.png) theo bước huấn luyện LoRA đa ngôn ngữ.
  (2) Biểu đồ cột nhóm (accuracy_comparison.png) so sánh pass@1 giữa model GỐC
      và model ĐÃ FINE-TUNE trên từng ngôn ngữ trong 6 ngôn ngữ (Python, C++,
      Java, JavaScript, Go, C#) và trung bình toàn hệ thống.
"""

import argparse
from collections import defaultdict
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nl2code_pipeline import config


def read_loss_csv(path):
    if not path or not os.path.exists(path):
        return [], []
    steps, losses = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("loss") in (None, ""):
                continue
            steps.append(int(float(row["step"])))
            losses.append(float(row["loss"]))
    return steps, losses


def compute_multilang_pass_rates(jsonl_path):
    """Trả về dict {lang: pass_rate} và trung bình cộng."""
    if not jsonl_path or not os.path.exists(jsonl_path):
        return {}, 0.0
    by_lang = defaultdict(list)
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            lang = row.get("language", "python")
            by_lang[lang].append(bool(row.get("passed")))

    rates = {
        lang: (sum(vals) / len(vals) if vals else 0.0)
        for lang, vals in by_lang.items()
    }
    all_vals = [v for vals in by_lang.values() for v in vals]
    overall = sum(all_vals) / len(all_vals) if all_vals else 0.0
    return rates, overall


def plot_loss_curve(steps, losses, out_path="loss_curve.png"):
    if not steps:
        print("Không tìm thấy dữ liệu loss để vẽ biểu đồ.")
        return
    plt.figure(figsize=(8.5, 5))
    plt.plot(steps, losses, linewidth=1.2, alpha=0.65, color="#2563eb", label="Loss từng bước")
    if len(losses) >= 10:
        window = max(5, len(losses) // 20)
        moving_avg = [
            sum(losses[max(0, i - window):i + 1]) / len(losses[max(0, i - window):i + 1])
            for i in range(len(losses))
        ]
        plt.plot(steps, moving_avg, linewidth=2.4, color="#dc2626",
                 label=f"Trung bình trượt (window={window})")
    plt.xlabel("Bước huấn luyện (training step)")
    plt.ylabel("Loss (cross-entropy)")
    plt.title("Biểu đồ hàm mất mát khi fine-tune LoRA Đa ngôn ngữ (6 ngôn ngữ)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Đã lưu biểu đồ loss vào: {out_path}")


def plot_accuracy_comparison(base_rates, base_avg, ft_rates, ft_avg,
                             out_path="accuracy_comparison.png"):
    langs = [
        l for l in config.SUPPORTED_LANGUAGES
        if l in base_rates or l in ft_rates
    ] or list(config.SUPPORTED_LANGUAGES)

    labels = [config.LANGUAGE_INFO[l]["display_name"] for l in langs] + ["Trung bình"]
    base_vals = [base_rates.get(l, 0.0) for l in langs] + [base_avg]
    ft_vals = [ft_rates.get(l, 0.0) for l in langs] + [ft_avg]

    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(10.5, 5.5))
    plt.bar(x - width / 2, base_vals, width, label="Model gốc (chưa fine-tune)", color="#94a3b8")
    plt.bar(x + width / 2, ft_vals, width, label="Model đã fine-tune Đa ngôn ngữ (LoRA)", color="#16a34a")

    for i, v in enumerate(base_vals):
        plt.text(i - width / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=8.5)
    for i, v in enumerate(ft_vals):
        plt.text(i + width / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=8.5, fontweight="bold")

    plt.xticks(x, labels)
    plt.ylabel("Tỉ lệ vượt qua kiểm thử (pass@1)")
    plt.ylim(0, 1.08)
    plt.title("So sánh pass@1 Đa ngôn ngữ: Model gốc vs Model đã fine-tune LoRA")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Đã lưu biểu đồ so sánh pass@1 đa ngôn ngữ vào: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss_csv", type=str, default="training_loss_log.csv")
    parser.add_argument("--base_results", type=str, default="base_multilang_results.jsonl")
    parser.add_argument("--finetuned_results", type=str, default="finetuned_multilang_results.jsonl")
    parser.add_argument("--loss_out", type=str, default="loss_curve.png")
    parser.add_argument("--accuracy_out", type=str, default="accuracy_comparison.png")
    args = parser.parse_args()

    steps, losses = read_loss_csv(args.loss_csv)
    plot_loss_curve(steps, losses, args.loss_out)

    base_rates, base_avg = compute_multilang_pass_rates(args.base_results)
    ft_rates, ft_avg = compute_multilang_pass_rates(args.finetuned_results)
    plot_accuracy_comparison(base_rates, base_avg, ft_rates, ft_avg, args.accuracy_out)

    print("\n=== BẢNG TÓM TẮT KẾT QUẢ 6 NGÔN NGỮ ===")
    for l in config.SUPPORTED_LANGUAGES:
        disp = config.LANGUAGE_INFO[l]["display_name"]
        b = base_rates.get(l, 0.0)
        f = ft_rates.get(l, 0.0)
        diff = f - b
        sign = "+" if diff >= 0 else ""
        print(f"  {disp:<12}: Base = {b:6.1%} | Fine-tuned = {f:6.1%} ({sign}{diff:.1%})")
    print(f"  {'TRUNG BÌNH':<12}: Base = {base_avg:6.1%} | Fine-tuned = {ft_avg:6.1%} ({'+' if ft_avg>=base_avg else ''}{ft_avg-base_avg:.1%})")


if __name__ == "__main__":
    main()