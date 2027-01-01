#!/usr/bin/env python3
"""Static anti-regression guard for proven RTX PRO 4000 Blackwell SFF red branches.

    python3 tools/check_rtx_sff_red_branches.py [--root PATH]

Fails closed if any proven RTX PRO 4000 SFF regression is re-introduced:
  1. L2::evict_first / L2::cache_hint / __ldcs in guarded RTX SFF decode kernels
     (48 MiB discrete L2; upstream 0f133c121a and v1.5.0 bypass regressed -2.5%..-4.2%).
  2. BF16 GDN Control packets in src/kernels/cuda/gdn_prompt.cu
     (upstream b9198c710 regressed -12.8% 100K MTP / -13.8% 2x75K with multi-chunk state drift).
  3. Lossy --route-tail-skip default changed away from 0 in include/basalt/model/route_flags.hpp.
  4. Aggregate SSD prefill in-flight byte cap disabled by default in
     src/models/qwen4exp/prefill/ssd_direct_reader.hpp.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

GUARDED_DECODE_KERNELS: tuple[str, ...] = (
    "src/kernels/cuda/stq_dense.cu",
    "src/kernels/cuda/stq_dense_ws.cu",
    "src/kernels/cuda/stq_pair_common.cuh",
    "src/kernels/cuda/mxfp4_cpasync.cuh",
    "src/kernels/cuda/native_mmvq_mx.cu",
    "src/kernels/cuda/native_mmvq_mx_cpasync.cuh",
    "src/kernels/cuda/native_mmvq_mx_ext.cuh",
    "src/kernels/cuda/nvfp4_grouped_mma.cuh",
    "src/models/qwen4exp/kernels/q80_vhead.cu",
)

FORBIDDEN_DECODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("evict_first", re.compile(r"\bevict_first(?:_policy)?\b|L2::evict_first")),
    ("L2::cache_hint", re.compile(r"L2::cache_hint")),
    ("__ldcs", re.compile(r"\b__ldcs\b")),
)

# Lex C/C++ string/char literals intact (inline PTX lives in string literals) while stripping // and /* */ comments.
_C_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/')


def strip_c_comments(source: str) -> str:
    """Strip // and /* */ comments while preserving string literals and exact line numbers."""
    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("//") or tok.startswith("/*"):
            return "".join("\n" if ch == "\n" else " " for ch in tok)
        return tok

    return _C_TOKEN_RE.sub(_replace, source)


def check_decode_kernels(root: pathlib.Path) -> list[str]:
    problems: list[str] = []
    for rel in GUARDED_DECODE_KERNELS:
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel}: guarded RTX SFF decode kernel is missing")
            continue
        code = strip_c_comments(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(code.splitlines(), start=1):
            for label, pat in FORBIDDEN_DECODE_PATTERNS:
                if pat.search(line):
                    problems.append(
                        f"{rel}:{lineno}: forbidden RTX SFF L2 bypass token '{label}' "
                        "(48 MiB discrete L2 regression guard)"
                    )
    return problems


def check_gdn_control_fp32(root: pathlib.Path) -> list[str]:
    rel = "src/kernels/cuda/gdn_prompt.cu"
    path = root / rel
    if not path.is_file():
        return [f"{rel}: guarded GDN prompt kernel is missing"]
    code = strip_c_comments(path.read_text(encoding="utf-8"))
    match = re.search(r"struct(?:\s+alignas\s*\([^)]*\))?\s+Control\s*\{([^}]*)\}\s*;", code, re.DOTALL)
    if not match:
        return [f"{rel}: struct Control definition not found (cannot verify FP32 GDN control packets)"]
    body = match.group(1)
    problems: list[str] = []
    if re.search(r"\b(?:__nv_bfloat16|__nv_bfloat162|bf16|uint16_t|__half)\b", body, re.IGNORECASE):
        problems.append(f"{rel}: struct Control uses narrow/BF16 storage (forbidden b9198c710 GDN drift red branch)")
    if not re.search(r"\bfloat\s+solve\s*\[\s*CK\s*\*\s*CK\s*\]\s*;", body):
        problems.append(f"{rel}: struct Control missing FP32 'float solve[CK * CK];'")
    if not re.search(r"\bfloat\s+mqk\s*\[\s*CK\s*\*\s*CK\s*\]\s*;", body):
        problems.append(f"{rel}: struct Control missing FP32 'float mqk[CK * CK];'")
    if not re.search(r"sizeof\s*\(\s*Control\s*\)\s*==\s*2176\b", code):
        problems.append(f"{rel}: missing FP32 Control packet static_assert 'sizeof(Control) == 2176'")
    return problems


def check_route_tail_skip_default(root: pathlib.Path) -> list[str]:
    rel = "include/basalt/model/route_flags.hpp"
    path = root / rel
    if not path.is_file():
        return [f"{rel}: route_flags.hpp is missing"]
    code = strip_c_comments(path.read_text(encoding="utf-8"))
    if not re.search(r"\bint\s+tail_skip\s*=\s*0\s*;", code):
        return [f"{rel}: RouteFlags::tail_skip must stay default=0 (lossy opt-in guard)"]
    return []


def check_prefill_inflight_default_on(root: pathlib.Path) -> list[str]:
    rel = "src/models/qwen4exp/prefill/ssd_direct_reader.hpp"
    path = root / rel
    if not path.is_file():
        return [f"{rel}: ssd_direct_reader.hpp is missing"]
    code = strip_c_comments(path.read_text(encoding="utf-8"))
    match = re.search(r"kDefaultPrefillMaxInflightBytes\s*=\s*([^;]+);", code)
    if not match:
        return [f"{rel}: kDefaultPrefillMaxInflightBytes definition not found"]
    expr = match.group(1).strip()
    if re.fullmatch(r"0+[uUlL]*|SIZE_MAX|std::numeric_limits<[^>]+>::max\(\)", expr):
        return [f"{rel}: kDefaultPrefillMaxInflightBytes must stay enabled (> 0, finite) by default, got '{expr}'"]
    return []


def check_all(root: pathlib.Path) -> list[str]:
    problems: list[str] = []
    problems.extend(check_decode_kernels(root))
    problems.extend(check_gdn_control_fp32(root))
    problems.extend(check_route_tail_skip_default(root))
    problems.extend(check_prefill_inflight_default_on(root))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify RTX PRO 4000 Blackwell SFF red branches stay excluded.")
    parser.add_argument("--root", type=pathlib.Path, default=ROOT, help="Repository root directory")
    args = parser.parse_args(argv)
    problems = check_all(args.root)
    if problems:
        print(f"rtx_sff_red_branches: {len(problems)} violation(s):", file=sys.stderr)
        for line in problems:
            print("  " + line, file=sys.stderr)
        return 1
    print(
        f"rtx_sff_red_branches: OK ({len(GUARDED_DECODE_KERNELS)} decode kernels clean, "
        "FP32 GDN Control=2176B, tail_skip=0, SSD prefill inflight cap default-ON)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
