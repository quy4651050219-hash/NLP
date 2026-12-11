"""
Sandbox biên dịch & thực thi mã nguồn ĐA NGÔN NGỮ (6 ngôn ngữ):
  - Python     : python3 solution.py
  - C++        : g++ -O2 -std=c++17 solution.cpp -o solution && ./solution
  - Java       : javac -encoding UTF-8 Main.java && java -ea Main
  - JavaScript : node solution.js
  - Go         : go test (hoặc go run) với bộ kiểm tra tự động lọc import thừa/thiếu
  - C#         : mcs -r:System.Numerics.dll Program.cs -out:Program.exe && mono Program.exe

Hỗ trợ cả 2 chế độ:
  1. run_in_sandbox(candidate_code, test_code, language, declaration, entry_point):
     Ghép mã ứng viên với bộ test, biên dịch và chạy kiểm thử tự động.
  2. run_standalone_code(code, language, stdin_data):
     Biên dịch và chạy trực tiếp một chương trình hoàn chỉnh với dữ liệu đầu vào stdin
     (dùng trên giao diện Gradio khi người dùng muốn chạy thử chương trình bất kỳ).
"""

import os
import re
import shutil
import subprocess
import sys
import uuid

from . import config

GO_STDLIB_MAP = {
    "testing": "testing",
    "fmt": "fmt",
    "math": "math",
    "strings": "strings",
    "strconv": "strconv",
    "sort": "sort",
    "reflect": "reflect",
    "bytes": "bytes",
    "unicode": "unicode",
    "regexp": "regexp",
    "md5": "crypto/md5",
    "sha256": "crypto/sha256",
    "hex": "encoding/hex",
    "big": "math/big",
    "bits": "math/bits",
    "utf8": "unicode/utf8",
    "slices": "slices",
    "maps": "maps",
    "bufio": "bufio",
    "os": "os",
    "io": "io",
}


def _balance_closing_braces(code: str) -> str:
    """Đảm bảo số ngoặc nhọn đóng '}' khớp với số ngoặc mở '{'."""
    opens = code.count("{")
    closes = code.count("}")
    if opens > closes:
        code = code.rstrip() + "\n" + ("}\n" * (opens - closes))
    return code


def _strip_outer_class(code: str, class_names=("Problem", "Solution", "Program")) -> str:
    """Nếu code được bọc trong `class Problem { ... }`, bóc lấy phần thân bên trong."""
    pattern = rf"^\s*(?:public\s+|internal\s+)?class\s+(?:{'|'.join(class_names)})\s*\{{(.*)\}}\s*$"
    m = re.search(pattern, code.strip(), re.DOTALL)
    if m:
        return m.group(1).strip()
    return code.strip()


def assemble_program(language: str, candidate_code: str, test_code: str,
                     declaration: str = "", entry_point: str = "") -> str:
    """
    Ghép (declaration + candidate_code + test_code) thông minh cho cả 6 ngôn ngữ,
    xử lý tự động cả trường hợp model sinh toàn bộ hàm/class lẫn trường hợp chỉ sinh phần thân.
    """
    lang = config.normalize_language(language)
    cand = candidate_code.strip()
    test = test_code.strip()
    decl = declaration.strip()

    if lang == "python":
        header = (
            "from typing import *\n"
            "import math, collections, heapq, itertools, functools, re, sys\n\n"
        )
        has_def = bool(re.search(r"^\s*def\s+\w+\s*\(", cand, re.MULTILINE))
        if not has_def and decl:
            lines = cand.split("\n")
            if lines and not lines[0].startswith((" ", "\t")):
                cand = "\n".join("    " + l if l.strip() else l for l in lines)
            body = f"{decl.rstrip()}\n{cand}"
        else:
            body = cand
        return f"{header}{body}\n\n{test}\n"

    if lang == "cpp":
        header = (
            "#include <bits/stdc++.h>\n"
            "#include <cassert>\n"
            "using namespace std;\n\n"
        )
        # Bỏ int main() nếu model tự sinh
        m_main = re.search(r"\bint\s+main\s*\(", cand)
        if m_main:
            cand = cand[:m_main.start()].rstrip()

        has_sig = bool(
            (entry_point and re.search(rf"\b{re.escape(entry_point)}\s*\(", cand))
            or re.search(r"\b\w+\s+\w+\s*\([^;]*\)\s*\{", cand)
        )
        if not has_sig and decl:
            full_fn = _balance_closing_braces(f"{decl}\n{cand}")
        else:
            full_fn = _balance_closing_braces(cand)

        # Nếu test của MultiPL-E bắt đầu bằng '}' dư (do ghép kiểu completion), bỏ '}' đầu
        if test.startswith("}"):
            test = test[1:].lstrip()
        return f"{header}{full_fn}\n\n#undef NDEBUG\n#include <cassert>\n{test}\n"

    if lang == "java":
        extra_imports = set(re.findall(r"^\s*import\s+[^;]+;", cand, re.MULTILINE))
        extra_imports.update(re.findall(r"^\s*import\s+[^;]+;", decl, re.MULTILINE))
        cand_no_imp = re.sub(r"^\s*(?:import|package)\s+[^;]+;\s*", "", cand, flags=re.MULTILINE).strip()

        # Xóa public class Main nếu model tự viết
        m_main = re.search(r"\bpublic\s+class\s+Main\b", cand_no_imp)
        if m_main:
            cand_no_imp = cand_no_imp[:m_main.start()].rstrip()

        # Đổi public class Solution/Problem -> class Solution
        cand_no_imp = re.sub(r"\bpublic\s+class\s+(Solution|Problem)\b", r"class \1", cand_no_imp)

        if re.search(r"\bclass\s+(Solution|Problem)\b", cand_no_imp):
            sol_class = _balance_closing_braces(cand_no_imp)
        elif (entry_point and re.search(rf"\b{re.escape(entry_point)}\s*\(", cand_no_imp)) or re.search(
            r"\b(?:public|private|protected|static)\s+\S+\s+\w+\s*\(", cand_no_imp
        ):
            sol_class = _balance_closing_braces("class Solution {\n" + cand_no_imp + "\n}")
        elif decl:
            decl_no_imp = re.sub(r"^\s*(?:import|package)\s+[^;]+;\s*", "", decl, flags=re.MULTILINE).strip()
            decl_no_imp = re.sub(r"\bpublic\s+class\s+(Solution|Problem)\b", r"class \1", decl_no_imp)
            sol_class = _balance_closing_braces(f"{decl_no_imp}\n{cand_no_imp}")
        else:
            sol_class = _balance_closing_braces("class Solution {\n" + cand_no_imp + "\n}")

        base_imports = [
            "import java.util.*;",
            "import java.lang.*;",
            "import java.math.*;",
            "import java.io.*;",
            "import java.util.stream.*;",
        ]
        all_imports = "\n".join(base_imports + sorted(extra_imports - set(base_imports)))
        if not re.search(r"\bclass\s+Main\b", test):
            test = f"public class Main {{\n    public static void main(String[] args) {{\n        {test}\n    }}\n}}"
        return f"{all_imports}\n\n{sol_class}\n\n{test}\n"

    if lang == "javascript":
        polyfill = (
            "const assert = require('node:assert');\n"
            "console.assert = (cond, msg) => { if (!cond) throw new Error(msg || 'AssertionError'); };\n\n"
        )
        has_fn = bool(
            (entry_point and re.search(rf"\b{re.escape(entry_point)}\b", cand))
            or re.search(r"\b(?:function\s+\w+|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=)", cand)
        )
        if not has_fn and decl:
            body = _balance_closing_braces(f"{decl}\n{cand}")
        else:
            body = _balance_closing_braces(cand)
        return f"{polyfill}{body}\n\n{test}\n"

    if lang == "go":
        # Bóc bỏ package và import khỏi candidate_code để tự tổng hợp import chuẩn
        cand_body = re.sub(r"^\s*package\s+\w+\s*", "", cand, flags=re.MULTILINE)
        cand_body = re.sub(r"^\s*import\s*\([\s\S]*?\)", "", cand_body, flags=re.MULTILINE)
        cand_body = re.sub(r'^\s*import\s+"[^"]+"\s*', "", cand_body, flags=re.MULTILINE).strip()

        if not re.search(r"\bfunc\s+\w+\s*\(", cand_body) and decl:
            # Lấy từ dòng func đầu tiên trong declaration
            m_func = re.search(r"(func\s+\w+\s*\([\s\S]*)$", decl)
            func_prefix = m_func.group(1).strip() if m_func else decl
            cand_body = _balance_closing_braces(f"{func_prefix}\n{cand_body}")
        else:
            cand_body = _balance_closing_braces(cand_body)

        combined = f"{cand_body}\n\n{test}"
        is_go_test = "testing.T" in test
        pkg_name = "main_test" if is_go_test else "main"

        used_imports = []
        for alias, imp_path in GO_STDLIB_MAP.items():
            if is_go_test and alias == "testing":
                used_imports.append(imp_path)
                continue
            if re.search(rf"\b{re.escape(alias)}\.", combined):
                used_imports.append(imp_path)

        imp_block = ""
        if used_imports:
            imp_lines = "\n".join(f'    "{p}"' for p in dict.fromkeys(used_imports))
            imp_block = f"import (\n{imp_lines}\n)\n\n"

        return f"package {pkg_name}\n\n{imp_block}{combined}\n"

    if lang == "csharp":
        usings = (
            "using System;\n"
            "using System.Numerics;\n"
            "using System.Diagnostics;\n"
            "using System.Collections.Generic;\n"
            "using System.Linq;\n"
            "using System.Text;\n"
            "using System.Security.Cryptography;\n"
            "using System.Text.RegularExpressions;\n\n"
        )
        cand_clean = re.sub(r"^\s*using\s+[^;]+;\s*", "", cand, flags=re.MULTILINE).strip()
        # Nếu có namespace {...}, bóc phần thân bên trong
        m_ns = re.search(r"^\s*namespace\s+[\w.]+\s*\{(.*)\}\s*$", cand_clean, re.DOTALL)
        if m_ns:
            cand_clean = m_ns.group(1).strip()

        inner = _strip_outer_class(cand_clean, class_names=("Problem", "Solution", "Program"))
        # Bỏ hàm Main nếu model tự viết
        m_main = re.search(r"\bpublic\s+static\s+(?:void|int)\s+Main\s*\(", inner)
        if m_main:
            inner = inner[:m_main.start()].rstrip()

        has_method_sig = bool(
            (entry_point and re.search(rf"\b{re.escape(entry_point)}\s*\(", inner))
            or re.search(r"\b(?:public|private|protected|static)\s+.+?\s+\w+\s*\(", inner)
        )
        if not has_method_sig and decl:
            m_sig = re.findall(r"(public\s+static\s+.+?\s+\w+\s*\([^)]*\)\s*\{)", decl)
            sig_line = m_sig[-1] if m_sig else "public static object Solve() {"
            method_code = _balance_closing_braces(f"{sig_line}\n{inner}")
        else:
            method_code = _balance_closing_braces(inner)

        # Chuẩn hóa test_code của MultiPL-E C#:
        # MultiPL-E tests bắt đầu bằng `}` (đóng method) và kết thúc bằng `}` (đóng class Problem).
        test_clean = test.replace("Debug.Assert(", "__Check(").strip()
        if test_clean.startswith("}"):
            test_clean = test_clean[1:].lstrip()
        if not re.search(r"\bstatic\s+void\s+Main\b", test_clean):
            test_clean = (
                f"public static void Main(string[] args) {{\n{test_clean}\n}}\n}}"
            )
        elif not test_clean.endswith("}"):
            test_clean = test_clean + "\n}"

        helper = "    private static void __Check(bool cond) { if (!cond) throw new Exception(\"AssertionFailed\"); }\n"
        return f"{usings}class Problem {{\n{helper}\n{method_code}\n\n{test_clean}\n"

    raise ValueError(f"Unsupported language: {lang}")


def _exec_program_in_dir(lang: str, full_source: str, workdir: str,
                         stdin_data: str = "", timeout: int = None) -> dict:
    """Biên dịch (nếu cần) và thực thi chương trình trong thư mục cô lập `workdir`."""
    timeout = timeout or config.SANDBOX_TIMEOUT_SEC

    if lang == "python":
        src_file = os.path.join(workdir, "solution.py")
        with open(src_file, "w", encoding="utf-8") as f:
            f.write(full_source)
        run_cmd = [sys.executable, src_file]
        compile_cmd = None

    elif lang == "cpp":
        src_file = os.path.join(workdir, "solution.cpp")
        bin_file = os.path.join(workdir, "solution.exe" if os.name == "nt" else "solution")
        with open(src_file, "w", encoding="utf-8") as f:
            f.write(full_source)
        compile_cmd = ["g++", "-O2", "-std=c++17", src_file, "-o", bin_file]
        run_cmd = [bin_file]

    elif lang == "java":
        src_file = os.path.join(workdir, "Main.java")
        with open(src_file, "w", encoding="utf-8") as f:
            f.write(full_source)
        compile_cmd = ["javac", "-encoding", "UTF-8", src_file]
        run_cmd = ["java", "-ea", "-cp", workdir, "Main"]

    elif lang == "javascript":
        src_file = os.path.join(workdir, "solution.js")
        with open(src_file, "w", encoding="utf-8") as f:
            f.write(full_source)
        compile_cmd = None
        run_cmd = ["node", src_file]

    elif lang == "go":
        with open(os.path.join(workdir, "go.mod"), "w", encoding="utf-8") as f:
            f.write("module sandbox\n\ngo 1.18\n")
        is_test = "package main_test" in full_source or "testing.T" in full_source
        fname = "solution_test.go" if is_test else "main.go"
        src_file = os.path.join(workdir, fname)
        with open(src_file, "w", encoding="utf-8") as f:
            f.write(full_source)
        compile_cmd = None
        run_cmd = ["go", "test", "-v"] if is_test else ["go", "run", src_file]

    elif lang == "csharp":
        src_file = os.path.join(workdir, "Program.cs")
        exe_file = os.path.join(workdir, "Program.exe")
        with open(src_file, "w", encoding="utf-8") as f:
            f.write(full_source)
        compile_cmd = ["mcs", "-r:System.Numerics.dll", src_file, f"-out:{exe_file}"]
        run_cmd = ["mono", exe_file] if os.name != "nt" else [exe_file]

    else:
        raise ValueError(f"Unsupported language: {lang}")

    # Bước 1: Biên dịch (với C++, Java, C#)
    if compile_cmd:
        try:
            c_proc = subprocess.run(
                compile_cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout
            )
        except FileNotFoundError as e:
            return {
                "ok": False, "stage": "compile",
                "log": f"Không tìm thấy trình biên dịch ({compile_cmd[0]}): {e}",
                "stdout": "", "stderr": str(e),
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False, "stage": "compile",
                "log": f"TIMEOUT khi biên dịch ({timeout}s).",
                "stdout": "", "stderr": "Compile TimeoutExpired",
            }
        if c_proc.returncode != 0:
            err_msg = (c_proc.stderr or c_proc.stdout or "Compile Error").strip()
            return {
                "ok": False, "stage": "compile",
                "log": f"[Lỗi biên dịch {config.LANGUAGE_INFO[lang]['display_name']}]\n{err_msg}",
                "stdout": c_proc.stdout, "stderr": c_proc.stderr,
            }

    # Bước 2: Chạy chương trình / bộ test
    try:
        r_proc = subprocess.run(
            run_cmd, cwd=workdir, input=stdin_data,
            capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as e:
        return {
            "ok": False, "stage": "runtime",
            "log": f"Không tìm thấy công cụ chạy ({run_cmd[0]}): {e}",
            "stdout": "", "stderr": str(e),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False, "stage": "runtime",
            "log": f"TIMEOUT: chương trình chạy quá {timeout}s (có thể do vòng lặp vô hạn hoặc chờ đọc stdin).",
            "stdout": "", "stderr": "Runtime TimeoutExpired",
        }

    if r_proc.returncode != 0:
        err_msg = (r_proc.stderr or r_proc.stdout or "Runtime / Assertion Error").strip()
        return {
            "ok": False, "stage": "runtime",
            "log": f"[Lỗi thực thi / Sai kết quả kiểm thử ({config.LANGUAGE_INFO[lang]['display_name']})]\n{err_msg}",
            "stdout": r_proc.stdout, "stderr": r_proc.stderr,
        }

    return {
        "ok": True, "stage": "ok",
        "log": (r_proc.stdout or "OK").strip(),
        "stdout": r_proc.stdout, "stderr": r_proc.stderr,
    }


def run_in_sandbox(candidate_code: str, test_code: str, language: str = "python",
                   declaration: str = "", entry_point: str = "") -> dict:
    """
    Ghép candidate_code + test_code theo ngôn ngữ đích, biên dịch và chạy trong sandbox.
    Trả về dict chuẩn:
        {
          "passed": int,
          "failed": int,
          "pass_rate": float,
          "errors": [str, ...],
          "crashed": bool,
          "crash_log": str,
          "stage": "compile" | "runtime" | "ok"
        }
    """
    lang = config.normalize_language(language)
    os.makedirs(config.SANDBOX_WORKDIR, exist_ok=True)
    workdir = os.path.join(config.SANDBOX_WORKDIR, f"run_{lang}_{uuid.uuid4().hex[:10]}")
    os.makedirs(workdir, exist_ok=True)

    try:
        full_source = assemble_program(
            lang, candidate_code, test_code, declaration=declaration, entry_point=entry_point
        )
        res = _exec_program_in_dir(lang, full_source, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    if res["ok"]:
        return {
            "passed": 1,
            "failed": 0,
            "pass_rate": 1.0,
            "errors": [],
            "crashed": False,
            "crash_log": "",
            "stage": "ok",
        }

    is_compile_err = res["stage"] == "compile"
    return {
        "passed": 0,
        "failed": 1,
        "pass_rate": 0.0,
        "errors": [res["log"]],
        "crashed": is_compile_err,
        "crash_log": res["log"],
        "stage": res["stage"],
    }


def run_standalone_code(code: str, language: str = "python", stdin_data: str = "") -> dict:
    """
    Biên dịch và chạy một chương trình độc lập (có hàm main / script) với stdin_data.
    Dùng cho giao diện tương tác Gradio khi người dùng muốn chạy thử trực tiếp.
    """
    lang = config.normalize_language(language)
    src = code.strip()

    # Với Java, nếu người dùng viết public class <TênKhácMain>, đổi thành class Main
    if lang == "java":
        src = re.sub(r"\bpublic\s+class\s+\w+", "public class Main", src, count=1)
        if "class Main" not in src and "static void main" in src:
            src = f"import java.util.*;\npublic class Main {{\n{src}\n}}"

    os.makedirs(config.SANDBOX_WORKDIR, exist_ok=True)
    workdir = os.path.join(config.SANDBOX_WORKDIR, f"standalone_{lang}_{uuid.uuid4().hex[:10]}")
    os.makedirs(workdir, exist_ok=True)
    try:
        return _exec_program_in_dir(lang, src, workdir, stdin_data=stdin_data)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)