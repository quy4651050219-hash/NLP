"""
Pipeline chính của hệ thống NL2Code ĐA NGÔN NGỮ:

    (NL description + Target Language: Python / C++ / Java / JS / Go / C#)
       |
    [spec_extractor]   -> đặc tả JSON theo ngôn ngữ mục tiêu
       |
    [test_generator]   -> bộ test tự động theo ngôn ngữ mục tiêu
       |
    (lặp tối đa MAX_ITERATIONS lần)
       |
    [code_generator]   -> sinh N candidate ở ngôn ngữ mục tiêu
       |
    [sandbox_executor] -> biên dịch & chạy kiểm thử trong sandbox đa ngôn ngữ
       |
    candidate pass -> trả kết quả
    ngược lại -> lấy log lỗi biên dịch/runtime -> feedback tự sửa lỗi (Self-Debug)
"""

from dataclasses import dataclass, field
from . import config, spec_extractor, test_generator, code_generator, sandbox_executor


@dataclass
class PipelineResult:
    language: str
    success: bool
    final_code: str
    pass_rate: float
    iterations_used: int
    spec: dict
    test_code: str
    history: list = field(default_factory=list)


def run_pipeline(nl_description: str, language: str = "python",
                 verbose: bool = True) -> PipelineResult:
    lang = config.normalize_language(language)
    disp = config.LANGUAGE_INFO[lang]["display_name"]

    if verbose:
        print(f"== Bước 1: Phân tích đặc tả bài toán cho ngôn ngữ [{disp}] ==")
    spec = spec_extractor.extract_spec(nl_description, language=lang)
    fn_name = spec.get("function_name", "solve")
    if verbose:
        print(f"  -> Ngôn ngữ: {disp} | function_name: {fn_name}")

    if verbose:
        print(f"== Bước 2: Sinh bộ test tự động ({disp}) ==")
    test_code = test_generator.generate_tests(spec, language=lang)

    best_candidate = ""
    best_pass_rate = -1.0
    best_errors = []
    error_feedback = ""
    history = []

    for iteration in range(1, config.MAX_ITERATIONS + 1):
        if verbose:
            print(f"== Vòng lặp {iteration}/{config.MAX_ITERATIONS}: Sinh & Biên dịch/Kiểm thử mã [{disp}] ==")

        candidates = code_generator.generate_candidates(
            spec, n=config.NUM_CANDIDATES_PER_ROUND, language=lang, error_feedback=error_feedback
        )

        round_log = {"iteration": iteration, "candidates": []}

        for idx, code in enumerate(candidates):
            result = sandbox_executor.run_in_sandbox(
                code, test_code, language=lang, entry_point=fn_name
            )
            round_log["candidates"].append({
                "index": idx,
                "pass_rate": result["pass_rate"],
                "stage": result["stage"],
                "errors": result["errors"][:2],
            })

            if verbose:
                status = "PASS ✅" if result["pass_rate"] >= 1.0 else f"FAIL ({result['stage']})"
                print(f"  candidate {idx}: {status}")

            if result["pass_rate"] > best_pass_rate or not best_candidate:
                best_pass_rate = result["pass_rate"]
                best_candidate = code
                best_errors = result["errors"] or [result["crash_log"]]

            if result["pass_rate"] >= config.PASS_THRESHOLD and not result["crashed"]:
                history.append(round_log)
                if verbose:
                    print(f"  ✅ Đã tìm được mã nguồn [{disp}] vượt qua bộ kiểm thử!")
                return PipelineResult(
                    language=lang,
                    success=True,
                    final_code=code,
                    pass_rate=result["pass_rate"],
                    iterations_used=iteration,
                    spec=spec,
                    test_code=test_code,
                    history=history,
                )

        history.append(round_log)
        error_feedback = "\n".join(best_errors) if best_errors else ""

    if verbose:
        print(f"⚠️ Hết {config.MAX_ITERATIONS} vòng lặp, trả về mã [{disp}] tốt nhất tìm được.")

    return PipelineResult(
        language=lang,
        success=False,
        final_code=best_candidate,
        pass_rate=max(best_pass_rate, 0.0),
        iterations_used=config.MAX_ITERATIONS,
        spec=spec,
        test_code=test_code,
        history=history,
    )