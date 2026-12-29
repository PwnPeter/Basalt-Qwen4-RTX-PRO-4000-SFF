<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  <code>SM 12.0a</code>-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — combining <strong>NVFP4 <code>dmtp</code> / MTP / DFlash-2</strong> (<strong>292.9 tok/s</strong> code, <strong>304.7 tok/s</strong> composite, <strong>6,551 tok/s</strong> prompt) with <strong>8-bit MXFP8 RAM &amp; direct NVMe SSD offload</strong> (+96.2% cold 25K prompt at 0.5 GiB pinned weight RAM), active vision (<strong>0.33 s</strong>), <strong>4/4 EXACT_512</strong> parity, and verified <strong>dual-GPU AMD + RTX coexistence</strong>.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,213 tok/s · Decode (1 user): 148.1 tok/s · Decode (2 users): 197.2 tok/s · 100K Context: 150.6 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3.1 (`sm_120a`, 0 spills across all 72 modified kernel entries), **vision active (0.33–0.37 s)**, **4/4 EXACT_512** greedy parity PASS across all 3 drafters vs pure AR (103.9–105.9 tok/s), 100K needle recall & 2× 75K (2/2) zero cross-lane bleed PASS, and **229/229 CPU tests PASS (0 skipped)**.

---

## Benchmarks

### NVFP4 Speculative Drafter Comparison (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | dmtp (Default) | MTP | DFlash-2 |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,382 tok/s | 5,329 tok/s | **5,429 tok/s** |
| Prompt 25K | 6,207 tok/s | 6,129 tok/s | **6,221 tok/s** |
| Prompt 51K | **6,551 tok/s** | 6,237 tok/s | 6,405 tok/s |
| Prompt 100K | **6,213 tok/s** | 5,927 tok/s | 5,799 tok/s |
| Decode Prose (1 user) | 148.1 tok/s | **152.0 tok/s** | 142.2 tok/s |
| Decode Code (1 user) | **292.9 tok/s** | 255.5 tok/s | 276.4 tok/s |
| Decode (2 users) | **197.2 tok/s** | 179.8 tok/s | 184.8 tok/s |
| 100K Context (1 user) | 150.6 tok/s | **155.7 tok/s** | 145.4 tok/s |
| 2× 75K Context (2 users) | 271.2 tok/s | 314.9 tok/s | **333.3 tok/s** |
| Vision | 0.37 s | 0.34 s | **0.33 s** |
| Host RAM | 17.2 GiB | **15.5 GiB** | 17.2 GiB |
| EXACT_512 Parity | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*Pure AR baseline: 103.9–105.9 tok/s (zero token divergence across 512 greedy tokens on all 3 drafters; greedy decode: 163.5 prose / 289.8 code / 373.8 structured on dmtp, 172.6 prose on MTP). Official community-1 preset (kv=int8): **304.7 tok/s composite** (201.6 conv · 396.6 struct · 161.6 prose · 5,459 16K PP · 5,507 64K PP). 100K needle recall and 2× 75K (2/2) isolation PASS on every drafter.*</sub>

### 8-Bit MXFP8 (58 GiB) & Direct NVMe SSD Offload (`kv=int8`, 60W Cap)

| Task | MXFP8 SSD (0.5 GiB RAM) | Stock Basalt SSD | MXFP8 RAM |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K (cold) | **3,254 tok/s** | 1,659 tok/s | 2,338 tok/s |
| Prompt 51K | **2,920 tok/s** | 2,588 tok/s | 2,767 tok/s |
| Prompt 100K | 3,182 tok/s | **3,563 tok/s** | 3,509 tok/s |
| Decode Prose (1 user) | 36.1 tok/s | 35.7 tok/s | **47.5 tok/s** |
| Decode Code (1 user) | 27.5 tok/s | 31.7 tok/s | **38.4 tok/s** |
| 100K & 2× 75K Needles | 1/1 · 2/2 PASS | 1/1 · 2/2 PASS | 1/1 · 2/2 PASS |
| Pinned Weight RAM | **0.5 GiB** | 0.5 GiB | 7.8 GiB |

<sub>*Aligned `O_DIRECT` file-expert stager with `--ram-reserve-mib 87040` holds pinned host weights to 0.5 GiB (19.6 GiB VRAM), delivering **+96.2% cold 25.6K prompt throughput vs stock Basalt v0.12.0** (3,254 vs 1,659 tok/s) with active vision.*</sub>

### Simultaneous Dual-GPU Coexistence (AMD Strix Halo iGPU + RTX PRO 4000 SFF 60W)

| RTX Profile | RTX Memory | AMD iGPU Impact | Simultaneous Live Output |
| :--- | :--- | :--- | :--- |
| **NVFP4 (default)** | 19.1 GiB VRAM · 11.1 GiB RAM | PP +1.1% · Decode +11.3% | **8,107 PP · 337.3 Decode tok/s** |
| MXFP8 RAM | 19.5 GiB VRAM · 6.8 GiB RAM | Decode -65.1% (DMA bus) | Shared LPDDR5X bus |
| MXFP8 SSD | 19.6 GiB VRAM · 0.5 GiB RAM | Decode -62.9% (0 evictions) | AMD model stays resident |

<sub>*Measured simultaneously on one 128 GiB LPDDR5X host running a large native model on AMD Strix Halo alongside Qwen4-35B-A3B on RTX PRO 4000 SFF: NVFP4 sustains 2,161 PP / 81.0 Decode on AMD (vs 2,137 / 72.8 solo) + 5,946 PP / 256.3 Decode on RTX (page-cache delta -0.11 GiB).*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Setup | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This Engine (NVFP4)** | 1× SFF (60W cap) | NVFP4 + dmtp / MTP | **292.9 tok/s** | 304.7 composite · 152.0 MTP prose · 6,551 PP |
| **This Engine (MXFP8)** | 1× SFF (60W cap) | MXFP8 (RAM / SSD) | **47.5 tok/s** | 36.1 SSD (0.5 GiB RAM) · 3,509 100K PP |
| [Stock Basalt v0.12.0](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1× SFF (60W cap) | NVFP4 + DFlash-2 | 293.5 tok/s | 149.1 prose · 6,494 PP · 1,659 MXFP8 SSD PP |
| [Basalt v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1× SFF (70W stock) | NVFP4 + DFlash-2 | 310.1 tok/s | 165.1 prose · 8,435 PP (+17% TDP, PCIe 5 ×8) |
| [Infernix v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1× SFF (60W cap) | NVFP4 + DFlash-2 | 244.9 tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1× SFF (70W stock) | Q4_K_M + MTP-1 | 147.0 tok/s | Patched 2K (138.3 base; 114.4 at 1M ctx) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2× SFF (70W stock) | Quantized | 84.0 tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2× SFF (70W stock) | GGUF Q4 | 71.0 tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 145 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for vLLM, SGLang, TensorRT-LLM, or Seppia as of 2026-12-29.*</sub>

---

## Key Optimizations

- **Aligned `O_DIRECT` File-Expert Stager (+96.2% Cold MXFP8 SSD Prompt):** Stages unpinned file-tier experts through a 4 KiB-aligned, demand-grown ring with bounded DMA tickets, lifting cold 25.6K MXFP8 SSD prefill from 1,659 to **3,254 tok/s** at **0.5 GiB** pinned host weight RAM.
- **Stable Route Grouping & Direct N-Gram Deduplication:** Groups expert routes once in first-occurrence order, fetches and decodes repeated direct prompt n-gram rows once, and queues prefetch advice only for distinct file misses.
- **Compact Shared Verifier & Register-Rolled PLE History:** Transfers QSA tables at active graph width (16,384 B → 32 × T B), fuses prompt residual conversion, and commits only accepted verifier rows directly from normalized PLE scratch (saving 288 KiB per batch row).
- **Captured DFlash-2 Selection & Direct MTP Normalization:** Captures DFlash-2 proposal selection inside the CUDA graph with compact mapped output, and normalizes MTP verifier rows directly with packed slot transfers (saving 2 MiB arena + 32 KiB/row scratch) — delivering **333.3 tok/s** (2× 75K, DFlash-2) and **152.0 tok/s** prose / **155.7** at 100K (MTP).
- **Zero-Spill SM 12.0a Kernels & Full Verification:** Single embedding load per channel, preloaded 2,048-wide GDN gate/beta weights, and zero local arrays in MTP conditional kernels (**0 spills / 0 stack frames** across all 72 modified kernel entries), validated by **229/229 CPU tests PASS (0 skipped)**, **4/4 EXACT_512**, and active vision (**0.33 s**).

---

## Quick Start

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), CUDA 13.3+, CMake 3.30+, Ninja, GCC 13+, Python 3.12+, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build Qwen4-only SM 12.0a binary and verify environment
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
./bin/basalt doctor

# 2. Serve NVFP4 (default dmtp; add --drafter mtp for prose/100K or --drafter dflash2 for 2x75K)
./bin/basalt serve --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --kv nvfp4 --max-context 163840 --ple-io direct --vision 0 --port 8080

# 3. Serve 8-bit MXFP8 with direct NVMe SSD offload (0.5 GiB pinned weight RAM for dual-GPU hosts)
./bin/basalt serve --model /path/to/Qwen4-35B-A3B-MXFP8.basalt \
  --kv int8 --max-context 163840 --ple-io direct --ram-reserve-mib 87040 --vision 0 --port 8080
```

Query OpenAI (`/v1/chat/completions`), Responses (`/v1/responses`), or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (`Copyright (c) 2026 Jesús Gulfo / Basalt Contributors`, MIT License).
- **Model Packs (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) packaged with RadixArk's DFlash-2 drafter at [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Jesús Gulfo / Basalt Contributors**.
