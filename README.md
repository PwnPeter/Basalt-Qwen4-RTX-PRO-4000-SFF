<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — featuring zero-tax unified <code>--drafter auto</code> (Arbiter v4: plain DFlash-2 ↔ MTP) with <strong>100% VRAM expert residency</strong> (<strong>424.0 tok/s</strong> cold community composite, <strong>657.2 tok/s</strong> structured, <strong>6,670 tok/s</strong> prompt, <strong>368.1 tok/s</strong> 2-user at 2×75K, <strong>8.8 s</strong> engine load), native-precision <strong>MXFP8 SSD offload</strong> at <strong>0.5 GiB RAM</strong> (<strong>+78%</strong> prefill, <strong>-0.53 GiB</strong> cache delta during live AMD dual-GPU coexistence), GPU vision (<strong>0.30 s</strong>), and <strong>12/12 real 0-draft AR EXACT_512</strong> parity.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,156 tok/s · Decode (1 user): 149.8 tok/s · Decode (2 users): 368.1 tok/s · 100K Context: 153.0 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 spills**), **100% permanent VRAM expert residency** (10,240/10,240 experts, 0 in RAM, zero-doorbell CUDA graph), **GPU vision active (0.30–0.33 s)**, Tools PASS, Reasoning PASS, **12/12 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity (`auto`, `dflash2`, `mtp`), 100K & 2× 75K (2/2) needles PASS, and **235/235 functional CPU CTests PASS (0 skipped)**.

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,988 tok/s | 5,389 tok/s | **6,600 tok/s** |
| Prompt 25.6K | **6,670 tok/s** | 6,206 tok/s | 6,058 tok/s |
| Prompt 51.2K | **6,663 tok/s** | 6,405 tok/s | 6,146 tok/s |
| Prompt 100K | **6,156 tok/s** | 5,921 tok/s | 5,846 tok/s |
| Decode Prose (1 user) | 143.7 tok/s | 143.5 tok/s | **149.8 tok/s** |
| Decode Code (1 user) | 271.7 tok/s | **277.7 tok/s** | 249.7 tok/s |
| Decode (2 users) | 183.1 tok/s | **190.5 tok/s** | 182.5 tok/s |
| 100K Context (1 user) | 135.1 tok/s | 146.7 tok/s | **153.0 tok/s** |
| 2× 75K Context (2 users) | 317.6 tok/s | **368.1 tok/s** | 283.3 tok/s |
| Vision (GPU) | 0.33 s | **0.30 s** | 0.31 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*Cold engine load on `auto`: **8.8 s** (21 s ready with warmup) vs 44.6 s stock Basalt v0.12 · 2-user server decode: 270.0 (`auto`) / **286.8** (`dflash2`) / 269.8 (`mtp`) tok/s · 100% VRAM residency (10,240/10,240 experts, 0% PCIe) · All 3 drafter modes pass 4/4 bit-identical EXACT_512 parity against pure 0-draft AR (`--spec 0`).*</sub>

### Same-Card Cold Community Suite vs Stock Basalt v0.12 (60W Cap)

| Benchmark | Basalt v1.2.0 | Stock v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **424.0 tok/s** | 316.5 tok/s | **+34.0%** |
| Structured Decode (99.2% acc) | **657.2 tok/s** | 417.8 tok/s | **+57.3%** |
| Conversational Decode | 187.9 tok/s | 190.2 tok/s | -1.2% |
| Prose Decode | 154.1 tok/s | 170.6 tok/s | -9.7% |
| Cold Engine Load (`auto`) | **8.8 s** | 44.6 s | **5.1× faster** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4): composite decode (**424.0 tok/s**) and structured decode (**657.2 tok/s**) also beat the stock 70 W PCIe 5.0 ×8 upstream record (310.1 / 405.6 tok/s) by **+36.7%** and **+62.0%**. Prefill: 5,008 tok/s (16K) / 5,298 tok/s (64K).*</sub>

### Native-Precision MXFP8 SSD Offload & Dual-GPU Coexistence (0.5 GiB RAM, 60W Cap)

| Task | Basalt v1.2.0 | Basalt v1.1.0 | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Prompt 25.6K | **1,830 tok/s** | 1,027 tok/s | **+78.1%** |
| Prompt 51.2K | **1,250 tok/s** | 983 tok/s | **+27.1%** |
| Prompt 100K | **1,634 tok/s** | 1,322 tok/s | **+23.6%** |
| Decode Prose (1 user) | 21.9 tok/s | 29.9 tok/s | Native 8-bit MXFP8 |
| Decode (2 users) | 24.5 tok/s | 51.6 tok/s | 2/2 needles @ 2× 75K |
| Host Weight RAM | **0.5 GiB** | 0.5 GiB | 4,664 experts on SSD |
| Dual-GPU Cache Delta | **-0.53 GiB** | +0.11 GiB | Zero OS cache growth |

<sub>*Measured on a 128 GiB UMA host running a live AMD Strix Halo workload simultaneously with RTX PRO 4000 SFF MXFP8 SSD streaming: `O_DIRECT` prefill + `IoBudgetPacer` yields **-0.53 GiB** OS page-cache delta (zero cache pollution, zero AMD slowdown vs -62.9% on stock MXFP8 SSD), with 1,195 tok/s RTX prompt during coexistence.*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **Basalt&nbsp;v1.2.0** | 1×&nbsp;60W | NVFP4&nbsp;auto | **424.0&nbsp;tok/s** | 657.2 struct · 6,670 PP · 8.8 s load |
| **Basalt&nbsp;v1.2.0** | 1×&nbsp;60W | NVFP4&nbsp;DF2 | **277.7&nbsp;tok/s** | 368.1 2×75K · 190.5 2-user · 0.30 s vis |
| **Basalt&nbsp;v1.2.0** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **21.9&nbsp;tok/s** | 1,830 PP · 0.5 GiB · -0.53 GiB cache |
| [Stock&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2026-12-30.*</sub>

---

## Key Optimizations

- **Zero-Tax Unified `--drafter auto` (Arbiter v4) & Plain DFlash-2 Preference:** Single-card auto serving prefers plain DFlash-2 over DMTP, keeps a zero-VRAM 64-row circular standby MTP ring (`DeferredMtpRingMeta`), replaces host-blocking `mtp.idle()` waits with GPU-side `cudaStreamWaitEvent`, and adds productive block locks, 2×75K MTP recovery, spike immunity, and exponential backoff — lifting `auto` code decode **+12.2%** (242.1 → 271.7 tok/s), `dflash2` 2×75K **+15.3%** (319.2 → 368.1 tok/s), and cold community composite to **424.0 tok/s** (657.2 tok/s structured).
- **Lossless SM 12.0a Kernels (0-ULP Bit-Exact):** Doubles `kHcFp8CombineColumns` 4 → 8 (folding 39 MoE combines per DFlash-2 verify window), extends `native_router_pair_plan_2048` to `T=1..16` with register-resident BF16 weight reuse (eliminating 40 standalone router launches per 2-user window), and skips redundant Q8 quantization on W8A8 int8 heads.
- **Faster MXFP8 SSD Offload & Zero-Pollution Dual-GPU Coexistence:** Fixes `IoBudgetPacer` out-of-order timestamp deficit accounting, adds hybrid adaptive SSD-to-VRAM swap staging (`SwapStage` + lazy bounce fallback), 2-stage speculative next-layer NVMe prefetch (`CpuWarm`), and skips host `Routes::build` on device-planned windows — boosting 0.5 GiB RAM MXFP8 SSD prefill **+78.1%** at 25K (1,830 tok/s), **+27.1%** at 51K, and **+23.6%** at 100K with **-0.53 GiB** OS cache delta alongside a live AMD Strix Halo workload.
- **100% Permanent VRAM Residency & 8.8 s Engine Load:** Preserves all **10,240/10,240** routed experts in VRAM (0 in RAM, zero-doorbell CUDA graph active) with elastic-KV headroom up to 163K context, cutting cold engine load from 44.6 s (stock) to **8.8 s** (21 s ready).
- **End-to-End Parity & Verification:** Verified **12/12 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity across `auto`, `dflash2`, and `mtp`, GPU vision (**0.30–0.33 s**), Tools & Reasoning PASS, 100K & 2× 75K (2/2) needle recall PASS, and **235/235 functional CPU CTests PASS (0 skipped)**.

---

## Quick Start

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), CUDA 13.3+, CMake 3.30+, Ninja, GCC 13+, Python 3.12+, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build Qwen4-only SM 12.0a binary and verify environment
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
./bin/basalt doctor

# 2. Serve NVFP4 (default --drafter auto; --drafter dflash2 for peak code/2×75K)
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
