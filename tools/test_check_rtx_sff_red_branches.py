"""Unit tests for tools/check_rtx_sff_red_branches.py (no GPU or build needed).

    python3 -m unittest tools.test_check_rtx_sff_red_branches
"""
from __future__ import annotations

import importlib.util
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "check_rtx_sff_red_branches", ROOT / "tools" / "check_rtx_sff_red_branches.py"
)
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)


def _write_clean_tree(base: pathlib.Path) -> None:
    for rel in guard.GUARDED_DECODE_KERNELS:
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "// doc comment: without evict_first or __ldcs so 48 MiB L2 stays hot\n"
            "/* block comment: L2::cache_hint disabled here */\n"
            "__device__ int load_ok(const int* p) { return __ldg(p); }\n",
            encoding="utf-8",
        )
    gdn = base / "src/kernels/cuda/gdn_prompt.cu"
    gdn.parent.mkdir(parents=True, exist_ok=True)
    gdn.write_text(
        "struct alignas(128) Control {\n"
        "    float solve[CK * CK];\n"
        "    float mqk[CK * CK];\n"
        "    float prefix[CK];\n"
        "    float suffix[CK];\n"
        "};\n"
        "static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2176, \"packet sizes\");\n",
        encoding="utf-8",
    )
    rf = base / "include/basalt/model/route_flags.hpp"
    rf.parent.mkdir(parents=True, exist_ok=True)
    rf.write_text("struct RouteFlags { int tail_skip = 0; float prior = 0.0f; };\n", encoding="utf-8")
    ssd = base / "src/models/qwen4exp/prefill/ssd_direct_reader.hpp"
    ssd.parent.mkdir(parents=True, exist_ok=True)
    ssd.write_text(
        "inline constexpr size_t kDefaultPrefillMaxInflightBytes = 96u << 20;\n"
        "static_assert(kDefaultPrefillMaxInflightBytes > 0, \"cap default on\");\n",
        encoding="utf-8",
    )


class RtxSffRedBranchGuardTest(unittest.TestCase):
    def test_live_repository_passes(self) -> None:
        self.assertEqual(guard.check_all(ROOT), [])

    def test_comments_do_not_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            _write_clean_tree(base)
            self.assertEqual(guard.check_all(base), [])

    def test_catches_evict_first_inline_ptx_in_stq_dense(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            _write_clean_tree(base)
            target = base / "src/kernels/cuda/stq_dense.cu"
            target.write_text(
                '__device__ void bad(unsigned s, const void* g, uint64_t p) {\n'
                '    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(s), "l"(g), "l"(p));\n'
                '    uint64_t pol = ptx::evict_first_policy();\n'
                '}\n',
                encoding="utf-8",
            )
            problems = guard.check_all(base)
            self.assertTrue(any("stq_dense.cu:2:" in m and "L2::cache_hint" in m for m in problems), problems)
            self.assertTrue(any("stq_dense.cu:3:" in m and "evict_first" in m for m in problems), problems)

    def test_catches_ldcs_in_mmvq_and_q80_vhead(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            _write_clean_tree(base)
            (base / "src/kernels/cuda/native_mmvq_mx.cu").write_text(
                "__device__ int load_bad(const int* p) { return __ldcs(p); }\n", encoding="utf-8"
            )
            (base / "src/models/qwen4exp/kernels/q80_vhead.cu").write_text(
                "__device__ float vhead_bad(const float* p) { return __ldcs(p); }\n", encoding="utf-8"
            )
            problems = guard.check_all(base)
            self.assertTrue(any("native_mmvq_mx.cu:1:" in m and "__ldcs" in m for m in problems), problems)
            self.assertTrue(any("q80_vhead.cu:1:" in m and "__ldcs" in m for m in problems), problems)

    def test_catches_bf16_gdn_control_packet_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            _write_clean_tree(base)
            (base / "src/kernels/cuda/gdn_prompt.cu").write_text(
                "struct alignas(128) Control {\n"
                "    __nv_bfloat16 solve[CK * CK];\n"
                "    __nv_bfloat16 mqk[CK * CK];\n"
                "    float prefix[CK];\n"
                "    float suffix[CK];\n"
                "};\n"
                "static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 1152, \"packet sizes\");\n",
                encoding="utf-8",
            )
            problems = guard.check_all(base)
            self.assertTrue(any("b9198c710" in m for m in problems), problems)
            self.assertTrue(any("sizeof(Control) == 2176" in m for m in problems), problems)

    def test_catches_nonzero_route_tail_skip_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            _write_clean_tree(base)
            (base / "include/basalt/model/route_flags.hpp").write_text(
                "struct RouteFlags { int tail_skip = 1; float prior = 0.0f; };\n", encoding="utf-8"
            )
            problems = guard.check_all(base)
            self.assertTrue(any("tail_skip" in m for m in problems), problems)

    def test_catches_zero_or_uncapped_prefill_inflight_default(self) -> None:
        bad_defs = (
            "inline constexpr size_t kDefaultPrefillMaxInflightBytes = 0;\nstatic_assert(kDefaultPrefillMaxInflightBytes > 0);\n",
            "inline constexpr size_t kDefaultPrefillMaxInflightBytes = 0u << 20;\nstatic_assert(kDefaultPrefillMaxInflightBytes > 0);\n",
            "inline constexpr size_t kDefaultPrefillMaxInflightBytes = (SIZE_MAX);\nstatic_assert(kDefaultPrefillMaxInflightBytes > 0);\n",
            "inline constexpr size_t kDefaultPrefillMaxInflightBytes = ~size_t{0};\nstatic_assert(kDefaultPrefillMaxInflightBytes > 0);\n",
            "inline constexpr size_t kDefaultPrefillMaxInflightBytes = 96u << 20;\n",
        )
        for bad in bad_defs:
            with tempfile.TemporaryDirectory() as tmp:
                base = pathlib.Path(tmp)
                _write_clean_tree(base)
                (base / "src/models/qwen4exp/prefill/ssd_direct_reader.hpp").write_text(bad, encoding="utf-8")
                problems = guard.check_all(base)
                self.assertTrue(any("kDefaultPrefillMaxInflightBytes" in m for m in problems), (bad, problems))


if __name__ == "__main__":
    unittest.main()
