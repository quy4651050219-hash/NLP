"""
Đánh giá pass@1 ĐA NGÔN NGỮ (6 ngôn ngữ: Python, C++, Java, JavaScript, Go, C#)
của model GỐC (base) và model ĐÃ FINE-TUNE (LoRA) trên bộ benchmark thực tế từ
Hugging Face:
  - Python, C++, Java, JavaScript : `bigcode/humanevalpack` (splits: python, cpp, java, js)
  - Go, C#                        : `nuprl/MultiPL-E` (splits: humaneval-go, humaneval-cs)

Tất cả bài toán đều được biên dịch & chạy kiểm thử THỰC TẾ trong sandbox cô lập
(`nl2code_pipeline/sandbox_executor.py`) bằng `python3`, `g++`, `javac`/`java`,
`node`, `go test`, và `mcs`/`mono`.
"""

import argparse
from collections import defaultdict
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nl2code_pipeline import config, code_generator, sandbox_executor

HUMANEVALPACK_CFG = {
    "python": "python",
    "cpp": "cpp",
    "java": "java",
    "javascript": "js",
}

MULTIPLE_CFG = {
    "go": "humaneval-go",
    "csharp": "humaneval-cs",
}


def load_benchmark_for_lang(lang: str, limit: int = None) -> list:
    """Tải danh sách bài toán chuẩn hóa cho một ngôn ngữ từ Hugging Face."""
    from datasets import load_dataset

    lang = config.normalize_language(lang)
    items = []

    if lang in HUMANEVALPACK_CFG:
        cfg_name = HUMANEVALPACK_CFG[lang]
        ds = load_dataset("bigcode/humanevalpack", cfg_name, split="test")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        for row in ds:
            items.append({
                "language": lang,
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "prompt": row["prompt"],
                "declaration": row["declaration"],
                "test": row["test"],
            })
    elif lang in MULTIPLE_CFG:
        cfg_name = MULTIPLE_CFG[lang]
        ds = load_dataset("nuprl/MultiPL-E", cfg_name, split="test")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        for row in ds:
            prompt = row["prompt"]
            tests = row["tests"]
            if lang == "go":
                m = re.search(r"candidate\s*:=\s*(\w+)", tests) or (
                    re.findall(r"func\s+(\w+)\s*\(", prompt)
                )
                entry_point = m.group(1) if hasattr(m, "group") else (m[-1] if m else "solve")
            else:
                m = re.findall(r"public\s+static\s+.+?\s+(\w+)\s*\(", prompt)
                entry_point = m[-1] if m else "Solve"
            items.append({
                "language": lang,
                "task_id": f"{config.LANGUAGE_INFO[lang]['display_name']}/{row['name']}",
                "entry_point": entry_point,
                "prompt": prompt,
                "declaration": prompt,
                "test": tests,
            })
    else:
        raise ValueError(f"Unsupported benchmark language: {lang}")

    return items


def evaluate_one_problem(item: dict, max_iterations: int = 1) -> dict:
    lang = item["language"]
    spec = {
        "language": lang,
        "function_name": item["entry_point"],
        "raw_benchmark_prompt": item["prompt"],
        "description": item["prompt"],
    }

    error_feedback = ""
    best_code = ""
    last_stage = "unknown"

    for iteration in range(1, max_iterations + 1):
        temp = 0.0 if iteration == 1 else 0.2
        code = code_generator.generate_code(
            spec, language=lang, error_feedback=error_feedback, temperature=temp
        )
        res = sandbox_executor.run_in_sandbox(
            code,
            item["test"],
            language=lang,
            declaration=item["declaration"],
            entry_point=item["entry_point"],
        )
        best_code = code
        last_stage = res["stage"]

        if res["pass_rate"] >= 1.0 and not res["crashed"]:
            return {
                "language": lang,
                "task_id": item["task_id"],
                "passed": True,
                "iterations": iteration,
                "stage": "ok",
                "code": code,
            }

        error_feedback = "\n".join(res["errors"]) or res["crash_log"]

    return {
        "language": lang,
        "task_id": item["task_id"],
        "passed": False,
        "iterations": max_iterations,
        "stage": last_stage,
        "code": best_code,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--languages", type=str, default="all",
        help="Danh sách ngôn ngữ cần đánh giá (phân cách bằng dấu phẩy) hoặc 'all' "
             "để đánh giá cả 6 ngôn ngữ: python,cpp,java,javascript,go,csharp",
    )
    parser.add_argument("--adapter_path", type=str, default="",
                         help="Đường dẫn adapter LoRA; để rỗng để đánh giá model GỐC (baseline)")
    parser.add_argument("--base_model", type=str,
                         default=os.getenv("NL2CODE_LOCAL_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct"))
    parser.add_argument("--limit_per_lang", type=int, default=25,
                         help="Số bài toán tối đa đánh giá cho mỗi ngôn ngữ (164 = toàn bộ)")
    parser.add_argument("--max_iterations", type=int, default=2,
                         help="Số vòng lặp sinh - tự sửa lỗi tối đa cho mỗi bài (1 = pass@1 một lượt)")
    parser.add_argument("--out", type=str, default="multilang_eval_results.jsonl")
    args = parser.parse_args()

    config.LOCAL_MODEL_NAME = args.base_model
    config.LOCAL_ADAPTER_PATH = args.adapter_path

    if args.languages.strip().lower() == "all":
        langs = list(config.SUPPORTED_LANGUAGES)
    else:
        langs = [config.normalize_language(x) for x in args.languages.split(",") if x.strip()]

    label = "FINE-TUNED (LoRA)" if args.adapter_path else "BASE (chưa fine-tune)"
    print(f"==================================================================")
    print(f"Đánh giá đa ngôn ngữ [{label}]")
    print(f"Ngôn ngữ: {', '.join(config.LANGUAGE_INFO[l]['display_name'] for l in langs)}")
    print(f"Số bài / ngôn ngữ: {args.limit_per_lang} | Số vòng tự sửa lỗi tối đa: {args.max_iterations}")
    print(f"==================================================================")

    all_results = []
    stats_by_lang = defaultdict(lambda: {"passed": 0, "total": 0})

    for lang in langs:
        disp = config.LANGUAGE_INFO[lang]["display_name"]
        problems = load_benchmark_for_lang(lang, limit=args.limit_per_lang)
        print(f"\n--- Ngôn ngữ: {disp} ({len(problems)} bài) ---")

        for idx, item in enumerate(problems, 1):
            print(f"  [{disp} {idx}/{len(problems)}] {item['task_id']} ...", end=" ", flush=True)
            res = evaluate_one_problem(item, max_iterations=args.max_iterations)
            all_results.append(res)
            stats_by_lang[lang]["total"] += 1
            stats_by_lang[lang]["passed"] += int(res["passed"])
            status_str = "PASS" if res["passed"] else f"FAIL ({res['stage']})"
            print(status_str, flush=True)

        p = stats_by_lang[lang]["passed"]
        t = stats_by_lang[lang]["total"]
        rate = p / t if t else 0.0
        print(f"==> Kết quả {disp} [{label}]: pass@1 = {rate:.1%} ({p}/{t})")

    total_passed = sum(v["passed"] for v in stats_by_lang.values())
    total_count = sum(v["total"] for v in stats_by_lang.values())
    overall_rate = total_passed / total_count if total_count else 0.0

    print("\n================ TỔNG KẾT ĐA NGÔN NGỮ ================")
    for lang in langs:
        disp = config.LANGUAGE_INFO[lang]["display_name"]
        p, t = stats_by_lang[lang]["passed"], stats_by_lang[lang]["total"]
        print(f"  - {disp:<12}: {(p/t if t else 0):.1%} ({p}/{t})")
    print(f"  * TRUNG BÌNH  : {overall_rate:.1%} ({total_passed}/{total_count})")
    print("======================================================")

    with open(args.out, "w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Đã lưu kết quả chi tiết vào: {args.out}")


if __name__ == "__main__":
    main()