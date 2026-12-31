<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — featuring zero-tax unified <code>--drafter auto</code> (Arbiter v4: plain DFlash-2 ↔ MTP), inline <code>io_uring</code> PLE streaming, fused SwiGLU MXFP8 prefill, and 48 MiB L2-aware SM 12.0a kernels (<strong>432.4 tok/s</strong> cold community composite, <strong>686.0 tok/s</strong> structured, <strong>6,751 tok/s</strong> prompt, <strong>178.9 tok/s</strong> 100K decode, <strong>2,104 tok/s</strong> 0.5 GiB RAM MXFP8 SSD prefill), GPU vision (<strong>0.29 s</strong>), and <strong>16/16 real 0-draft AR EXACT_512</strong> parity across both <code>nvfp4</code> and <code>int8</code> KV.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,510 tok/s · Decode (1 user): 158.4 tok/s · Decode (2 users): 335.5 tok/s · 100K Context: 178.9 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 local spills**, -2 stack spills vs v1.2.0), **100% permanent VRAM expert residency** on NVFP4 (10,240/10,240 experts, 0% PCIe, zero-doorbell CUDA graph), **GPU vision active (0.29–0.37 s)**, Tools PASS, Reasoning PASS, **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity (`auto`, `dflash2`, `mtp` on `nvfp4` KV + `auto` on `int8` KV), **11/11 GPU kernel parity tests PASS**, and **239/239 functional CPU CTests PASS (0 skipped)**.

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,253 tok/s | 5,557 tok/s | **6,736 tok/s** |
| Prompt 25.6K | 6,191 tok/s | **6,503 tok/s** | 6,181 tok/s |
| Prompt 51.2K | 6,486 tok/s | **6,751 tok/s** | 6,459 tok/s |
| Prompt 100K | 6,258 tok/s | **6,510 tok/s** | 6,263 tok/s |
| Decode Prose (1 user) | 150.9 tok/s | 152.7 tok/s | **158.4 tok/s** |
| Decode Code (1 user) | 261.2 tok/s | **281.5 tok/s** | 251.2 tok/s |
| Decode (2 users) | 185.5 tok/s | **200.2 tok/s** | 189.2 tok/s |
| 100K Context (1 user) | 161.1 tok/s | 154.3 tok/s | **178.9 tok/s** |
| 2× 75K Context (2 users) | 328.9 tok/s | **335.5 tok/s** | 292.9 tok/s |
| Vision (GPU) | 0.37 s | **0.29 s** | 0.30 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*Cold engine load on `auto`: **9.0 s** (21 s ready with warmup) vs 44.6 s stock Basalt v0.12 · 2-user server decode: 271.1 (`auto`) / **307.8** (`dflash2`) / 274.0 (`mtp`) tok/s · 2× 75K finishes in **27.8 s** wall on `dflash2` (5,900 tok/s aggregate prompt, -1.5 s vs v1.2.0) · `--kv int8` `auto` also passes 4/4 bit-identical EXACT_512 parity against 0-draft AR (`16/16` total).*</sub>

### Same-Card Cold Community Suite vs Stock Basalt v0.12 (60W Cap)

| Benchmark | Basalt v1.3.0 | Stock v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **432.4 tok/s** | 316.5 tok/s | **+36.6%** |
| Structured Decode (99.3% acc) | **686.0 tok/s** | 417.8 tok/s | **+64.2%** |
| Conversational Decode | **215.5 tok/s** | 190.2 tok/s | **+13.3%** |
| Prose Decode | 164.4 tok/s | 170.6 tok/s | -3.6% |
| Prefill 16K | **5,692 tok/s** | 5,008 tok/s* | **+13.7%** |
| Prefill 64K | **5,927 tok/s** | 5,298 tok/s* | **+11.9%** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4, `--kv int8`): composite decode (**432.4 tok/s**) and structured decode (**686.0 tok/s**) beat both same-card stock v0.12 and the 70 W PCIe 5.0 ×8 upstream record (310.1 / 405.6 tok/s, **+39.4%** / **+69.1%**). \*Prefill 16K/64K baseline column shows v1.2.0 on the same card.*</sub>

### Native-Precision MXFP8 SSD Offload & Dual-GPU Coexistence (0.5 GiB RAM, 60W Cap)

| Task | Basalt v1.3.0 | Basalt v1.2.0 | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Prompt 4K | **692 tok/s** | 456 tok/s | **+51.6%** |
| Prompt 25.6K | **2,104 tok/s** | 1,830 tok/s | **+15.0%** (+105% vs v1.1) |
| Prompt 51.2K | **1,397 tok/s** | 1,250 tok/s | **+11.8%** |
| Prompt 100K | **1,666 tok/s** | 1,634 tok/s | **+2.0%** |
| Decode Prose (1 user) | **21.9 tok/s** | 21.9 tok/s | 31.1 tok/s peak (cool NVMe) |
| Host Weight RAM | **0.5 GiB** | 0.5 GiB | 19.8 GiB VRAM (+400 MiB) |
| Dual-GPU Cache Delta | **-0.23 GiB** | -0.53 GiB | 11.5 tok/s coexist (+97%) |

<sub>*Measured on a 128 GiB UMA host alongside a live AMD Strix Halo workload: lazy kernel loading frees +400 MiB VRAM (`19.8 GiB` resident experts, 4,539 on SSD vs 4,664 in v1.2.0) while `O_DIRECT` + inline `io_uring` `GETEVENTS` keeps OS page-cache growth negative (**-0.23 GiB**) and doubles coexistence RTX decode (5.8 → **11.5 tok/s**). Sustained multi-minute MXFP8 streaming can thermally throttle compact OEM NVMe drives; cool-SSD decode reaches 21.9 tok/s avg (31.1 tok/s peak).*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Basalt&nbsp;v1.3.0** | 1×&nbsp;60W | NVFP4&nbsp;auto | **432.4&nbsp;tok/s** | 686.0 struct · 5,927 PP64K · 9.0 s load |
| **Basalt&nbsp;v1.3.0** | 1×&nbsp;60W | NVFP4&nbsp;DF2 | **281.5&nbsp;tok/s** | 6,751 PP51K · 200.2 2-user · 0.29 s vis |
| **Basalt&nbsp;v1.3.0** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **21.9&nbsp;tok/s** | 2,104 PP25K · 0.5 GiB · -0.23 GiB cache |
| [Stock&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2026-12-31.*</sub>

---

## Key Optimizations

- **Inline `io_uring` `GETEVENTS` PLE Streaming & Chunk Dedup:** Drives direct PLE bursts inline on the caller thread with `IORING_REGISTER_FILES` + `IORING_ENTER_GETEVENTS` and deduplicates direct PLE reads across the full prefill chunk — lifting 100K decode **+16.9%** on `mtp` (178.9 tok/s) and **+19.2%** on `auto` (161.1 tok/s), short prose **+5–7%**, and MXFP8 SSD 4K/25K prefill to **692 / 2,104 tok/s**.
- **Fused SwiGLU MXFP8 Prefill & Zero-Spill L2-Aware INT8 GEMM:** Fuses SwiGLU directly into both dense and MoE MXFP8 prefill epilogues, eliminates producer-warp spills in INT8 prefill GEMM (-2 stack spills, 0 local spills), skips dead final-layer prefill tails, and retains **48 MiB L2 super-chunking** in GDN prefill for 432 GB/s discrete SFF silicon — lifting community 16K/64K prefill **+13.7% / +11.9%** (5,692 / 5,927 tok/s).
- **Direct INT8 Verify Attention & Scoped Device Atomics:** Decodes INT8 KV directly into tensor-core MMA fragments (lifting community composite to **432.4 tok/s**, structured **686.0 tok/s**, conversational **215.5 tok/s**), fuses resident FP16 solo attention setup, and replaces heavy full-device fences with scoped acquire/release doorbell ordering.
- **Zero-Tax Unified `--drafter auto` (Arbiter v4) & Lazy-Load MXFP8 Headroom:** Retains Arbiter v4 plain DFlash-2 preference, zero-VRAM standby MTP ring, 100% NVFP4 VRAM residency (10,240/10,240 experts, 9.0 s load), and clean between-window loan return (98.8–99.3% expert cache hit at 2×75K), while keeping lazy kernel loading when experts exceed card VRAM (+400 MiB VRAM / +125 resident experts on MXFP8 SSD).
- **End-to-End Parity & Verification:** Verified **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity across `auto`, `dflash2`, `mtp` (`nvfp4` KV) and `auto` (`int8` KV), **11/11 GPU kernel parity tests PASS**, GPU vision (**0.29–0.37 s**), Tools & Reasoning PASS, and **239/239 functional CPU CTests PASS (0 skipped)**.

---

## Quick Start

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), CUDA 13.3+, CMake 3.30+, Ninja, GCC 13+, Python 3.12+, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build Qwen4-only SM 12.0a binary and verify environment
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
./bin/basalt doctor

# 2. Serve NVFP4 (default --drafter auto; --drafter dflash2 for peak code/PP; --drafter mtp for 100K TG)
./bin/basalt serve --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --kv nvfp4 --max-context 163840 --ple-io direct --vision 0 --port 8080

# 3. Serve MXFP8 with bus-friendly SSD offload (0.5 GiB RAM for dual-GPU hosts)
./bin/basalt serve --model /path/to/Qwen4-35B-A3B-MXFP8.basalt \
  --kv int8 --max-context 163840 --ple-io direct --ram-reserve-mib 87040 --vision 0 --port 8080
```

Query OpenAI (`/v1/chat/completions`), Responses (`/v1/responses`), or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (`Copyright (c) 2026 Jesús Gulfo / Basalt Contributors`, MIT License).
- **Model Packs (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) packaged with RadixArk's DFlash-2 drafter at [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Jesús Gulfo / Basalt Contributors**.
