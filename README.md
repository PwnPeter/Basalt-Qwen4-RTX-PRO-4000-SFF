<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — featuring adaptive <code>--drafter auto</code> (DFlash-2 ↔ MTP Arbiter v2) with <strong>100% VRAM expert residency</strong> (<strong>6,712 tok/s</strong> prompt, <strong>278.4 tok/s</strong> code, <strong>294.3 tok/s</strong> 2-user, <strong>159.9 tok/s</strong> at 100K, <strong>13.5 s</strong> boot), native-precision <strong>MXFP8 SSD streaming</strong> at <strong>0.5 GiB RAM</strong> with <strong>zero-degradation dual-GPU AMD + RTX coexistence (+0.5%)</strong>, active vision (<strong>0.33 s</strong>), and <strong>4/4 EXACT_512</strong> parity.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,293 tok/s · Decode (1 user): 146.9 tok/s · Decode (2 users): 294.3 tok/s · 100K Context: 159.9 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 spills**), **100% permanent VRAM expert residency** (10,240/10,240 experts, 0 in RAM, zero-doorbell CUDA graph active), **vision active (0.33 s)**, Tools PASS, Reasoning PASS, **4/4 EXACT_512** bit-identical greedy parity across all 4 drafter modes (`auto`, `dflash2`, `mtp`, `dmtp`), 100K & 2× 75K (2/2) needles PASS, and **234/234 non-env CPU unit tests PASS (0 skipped)**.

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | **6,419 tok/s** | 5,386 tok/s | 6,392 tok/s |
| Prompt 25.6K | **6,712 tok/s** | 6,198 tok/s | 5,909 tok/s |
| Prompt 51.2K | **6,676 tok/s** | 6,405 tok/s | 6,012 tok/s |
| Prompt 100K | **6,293 tok/s** | 5,941 tok/s | 5,671 tok/s |
| Decode Prose (1 user) | **146.9 tok/s** | 143.6 tok/s | 144.2 tok/s |
| Decode Code (1 user) | 242.1 tok/s | **278.4 tok/s** | 239.9 tok/s |
| Decode (2 users) | 264.8 tok/s | **294.3 tok/s** | 257.3 tok/s |
| 100K Context (1 user) | 142.2 tok/s | **159.9 tok/s** | 147.2 tok/s |
| 2× 75K Context (2 users) | 317.2 tok/s | **319.2 tok/s** | 298.8 tok/s |
| Vision | **0.33 s** | **0.33 s** | **0.33 s** |
| EXACT_512 Parity | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*Cold boot on `auto`: **13.5 s** engine load (24 s with warmup) vs 44.6 s stock Basalt v0.12 · 100% VRAM residency (10,240/10,240 experts, 0 in RAM) · All 4 modes pass 4/4 EXACT_512 bit-identical parity (`code_py`, `prose_tech`, `math_step`, `json_struct`), 100K & 2× 75K (2/2) needles, Tools, and Reasoning.*</sub>

### Same-Card Greedy EXACT_512 vs Stock Basalt v0.12 (60W Cap)

| Workload | Basalt v1.1.0 (auto) | Stock Basalt v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Prose (`prose_tech`) | **177.6 tok/s** | 108.3 tok/s | **+64.0%** |
| Code (`code_py`) | **252.6 tok/s** | 151.2 tok/s | **+67.1%** |
| Math (`math_step`) | **292.0 tok/s** | 202.1 tok/s | **+44.5%** |
| JSON (`json_struct`) | **366.5 tok/s** | 321.2 tok/s | **+14.1%** |
| Cold Boot (engine load) | **13.5 s** | 44.6 s | **3.3× faster** |

### Native-Precision MXFP8 SSD Streaming (0.5 GiB RAM, 60W Cap)

| Task | MXFP8 SSD | Notes |
| :--- | ---: | :--- |
| Prompt 100K | **1,322 tok/s** | Direct NVMe streaming |
| Decode Prose (1 user) | **29.9 tok/s** | Native 8-bit MXFP8 |
| Decode Code (1 user) | **27.3 tok/s** | Native 8-bit MXFP8 |
| Decode (2 users) | **94.0 tok/s** | 2-stream aggregate |
| 100K Context (1 user) | **25.7 tok/s** | Needle recall PASS |
| 2× 75K Context (2 users) | **78.0 tok/s** | 2/2 needles PASS |
| Cold Boot | **28.9 s** | 0.5 GiB RAM (+0.11 GiB page cache) |

### Simultaneous Dual-GPU Coexistence (AMD Strix Halo `gfx1151` + RTX PRO 4000 SFF 60W)

| Profile | RTX Output | AMD iGPU Impact | Combined / Notes |
| :--- | ---: | :--- | :--- |
| **NVFP4 (`auto`)** | **218.4 tok/s** | **79.4 tok/s** (0 evictions) | **297.7 tok/s** (+0.19 GiB cache) |
| **MXFP8 SSD (`v1.1.0`)** | **50.7 tok/s** | **+0.5%** (72.95 → 73.35 tok/s) | **Zero AMD slowdown** (0.5 GiB RAM) |
| Stock MXFP8 SSD | — | -62.9% decode slowdown | Saturated shared LPDDR5X bus |

<sub>*Measured simultaneously on one 128 GiB UMA host running an active model on AMD Strix Halo alongside Qwen4 35B A3B on RTX PRO 4000 SFF: `IoBudgetPacer` + `HotExpertStickiness` eliminates host-RAM bus contention completely (-62.9% → +0.5%).*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Basalt&nbsp;v1.1.0** | 1×&nbsp;60W | NVFP4&nbsp;DF2 | **278.4&nbsp;tok/s** | 294.3 2-user · 6,712 PP · 159.9 100K |
| **Basalt&nbsp;v1.1.0** | 1×&nbsp;60W | NVFP4&nbsp;auto | **252.6&nbsp;tok/s** | 177.6 prose greedy · 13.5 s boot |
| **Basalt&nbsp;v1.1.0** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **29.9&nbsp;tok/s** | 94.0 2-user · 0.5 GiB · +0.5% AMD |
| [Basalt v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB |
| [Stock Basalt v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 151.2&nbsp;tok/s | 108.3 prose · 44.6 s boot (same card) |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for vLLM, SGLang, TensorRT-LLM, or Seppia as of 2026-12-30.*</sub>

---

## Key Optimizations

- **Adaptive `--drafter auto` Arbiter v2 & 100% VRAM Residency:** Default lossless multi-regime arbiter routing solo prose (4-round threshold), structured/code series locks, and 3-way 2× 75K concurrency across `dmtp`, `dflash2`, and native `MTP` with zero-tax deferred tap rings — while preserving **10,240/10,240 VRAM-resident experts (0 in RAM)** and elastic-KV headroom (**+64.0%** prose / **+67.1%** code vs stock Basalt v0.12).
- **Zero-Degradation Dual-GPU SSD Offload (`IoBudgetPacer` + `HotExpertStickiness`):** Adaptive DMA token-bucket pacing and persistent cross-request expert stickiness eliminate shared LPDDR5X contention, turning simultaneous AMD Strix Halo decode impact from **-62.9% to +0.5%** at **0.5 GiB** pinned host weight RAM.
- **Fused & PDL-Chained SM 12.0a Kernels (0 Spills):** Fused DMTP `combine + norm`, vectorized `uint4`/`float4` taps and post-ops, PDL-chained decode/verify kernels, 4K zero-loan prefill, and disjoint mapped batch segment copies — reaching **6,712 tok/s** prompt, **294.3 tok/s** 2-user decode, and **159.9 tok/s** at 100K with **0 register spills**.
- **Deadlock-Free 2-Layer SSD Lookahead & 13.5 s Cold Boot:** Isolates `Stager` lookahead prefetch onto dedicated `pre_threads`, skips already-ahead-staged experts to prevent `StageRing` slot leaks, and preserves default read-ahead under RAM reserve — cutting NVFP4 boot from 44.6 s to **13.5 s** (24 s with warmup) and MXFP8 SSD boot to **28.9 s**.
- **End-to-End Parity & Test Coverage:** Verified **4/4 EXACT_512** bit-identical parity across all 4 drafter modes, active vision (**0.33 s**), Tools & Reasoning PASS, 100K & 2× 75K (2/2) needle recall PASS, and **234/234 non-env CPU unit tests PASS (0 skipped)**.

---

## Quick Start

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), CUDA 13.3+, CMake 3.30+, Ninja, GCC 13+, Python 3.12+, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build Qwen4-only SM 12.0a binary and verify environment
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
./bin/basalt doctor

# 2. Serve NVFP4 (default --drafter auto; --drafter dflash2 for peak code/2-user/100K)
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
