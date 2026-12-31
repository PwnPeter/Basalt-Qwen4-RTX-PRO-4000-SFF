<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — built around our <strong>Zero-Latency Hybrid Speculative Arbiter (<code>--drafter auto</code>: DFlash-2 ↔ MTP)</strong> that switches at the exact right moment with <strong>0% switching tax</strong>, hole-free <code>DeferredTapRing::spills()</code> context preservation, spare-row 2nd-choice verification, and pooled <code>RateLead</code> yield routing — delivering <strong>700.4 tok/s</strong> structured, <strong>396.4 tok/s</strong> 2×75K concurrent (<strong>+18.2%</strong>), <strong>179.9 tok/s</strong> 100K decode, <strong>39.5 tok/s</strong> cool-NVMe MXFP8 SSD decode (<strong>52.9 tok/s</strong> peak, <strong>+73%</strong>, 0.5 GiB RAM), GPU vision (<strong>0.30 s</strong>), and <strong>16/16 real 0-draft AR EXACT_512</strong> parity.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-arbiter">Hybrid DFlash-2 ↔ MTP</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,545 tok/s · Decode (1 user): 160.8 tok/s · Decode (2 users): 396.4 tok/s · 100K + MXFP8 SSD: 179.9 / 39.5 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 local spills**, **-94** stack-frame kernels vs v1.3.0: `400 → 306`, **-56.2%** total stack bytes), **100% permanent VRAM expert residency** on NVFP4 (10,240/10,240 experts, 0% PCIe, zero-doorbell CUDA graph), **GPU vision active (0.30–0.31 s)**, Tools PASS, Reasoning PASS, **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity (`auto`, `dflash2`, `mtp` on `nvfp4` KV + `auto` on `int8` KV), **26/26 GPU kernel parity tests PASS**, and **243/243 CPU CTests PASS (0 skipped)**.

---

## Zero-Latency Hybrid Arbiter

`--drafter auto` (enabled by default) keeps both **DFlash-2** (parallel block drafter with spare-row 2nd-choice verification) and native **MTP** armed in a zero-VRAM standby ring, flushing `DeferredTapRing::spills()` before wrap so **DFlash-2 never loses its captured CUDA graph or context across long MTP stretches** — switching at the exact right boundary with **0% switching tax** and **16/16 bit-identical AR parity**:

| Workload / Regime | Active Drafter | Switching Trigger | Measured Result (60W) |
| :--- | :--- | :--- | :--- |
| Code, JSON & Structured | **DFlash-2** (2nd choice) | Productive block lock (`kept ≥ 4`) / wide series (`0` probes) | **270–282** code · **700.4** struct |
| Reasoning (`<think>` / `[THINK]`) | **MTP** (instant Gate 2) | `<think>` → `MTP` immediately; `</think>` → `DFlash-2` | **0%** switch tax · hole-free ring |
| Short Prose & Thin Text | **MTP** (pooled `RateLead`) | Sub-productive (`kept < 3`) + pooled `RateLead` favors MTP | **154.6–160.8** prose · zero churn |
| 100K Context (1 user) | **MTP ↔ DFlash-2** | Sub-productive (`kept < 4`) → `MTP`; filled blocks → `DFlash-2` | **179.9** MTP · **153.9** auto |
| 2 Users (Short & 2× 75K) | **DFlash-2 → MTP fallback** | Low-entropy C2 → `DFlash-2`; `<think>` / high entropy / C≥4 → `MTP` | **362.4** auto · **396.4** DF2 |

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,260 tok/s | 5,493 tok/s | **6,659 tok/s** |
| Prompt 25.6K | 6,209 tok/s | **6,333 tok/s** | 6,187 tok/s |
| Prompt 51.2K | 6,466 tok/s | **6,671 tok/s** | 6,450 tok/s |
| Prompt 100K | 6,277 tok/s | **6,545 tok/s** | 6,284 tok/s |
| Decode Prose (1 user) | 154.6 tok/s | 158.0 tok/s | **160.8 tok/s** |
| Decode Code (1 user) | 270.0 tok/s | **282.1 tok/s** | 254.1 tok/s |
| Decode (2 users) | 193.4 tok/s | **203.6 tok/s** | 191.4 tok/s |
| 100K Context (1 user) | 153.9 tok/s | 151.3 tok/s | **179.9 tok/s** |
| 2× 75K Context (2 users) | 362.4 tok/s | **396.4 tok/s** | 298.1 tok/s |
| Vision (GPU) | 0.31 s | **0.30 s** | 0.31 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*2-user server decode: 295.7 (`auto`, +9.1% vs v1.3.0) / **306.0** (`dflash2`) / 275.0 (`mtp`) tok/s · 2× 75K server decode: **251.5** (`dflash2`, +13.9% vs v1.3.0) / 225.7 (`auto`, +3.1%) / 201.4 (`mtp`, +5.3%) tok/s, 2/2 needles PASS on every mode · `--kv int8` `auto` also passes 4/4 bit-identical EXACT_512 parity against 0-draft AR (16/16 total).*</sub>

### Same-Card Cold Community Suite vs Upstream Basalt v0.12 (60W Cap)

| Benchmark | This Engine (v1.4.0) | Upstream v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **429.5 tok/s** | 316.5 tok/s | **+35.7%** |
| Structured Decode (99.3% acc) | **700.4 tok/s** | 417.8 tok/s | **+67.6%** |
| Conversational Decode | **202.9 tok/s** | 190.2 tok/s | **+6.7%** |
| Prose Decode | **182.6 tok/s** | 170.6 tok/s | **+7.0%** |
| Prefill 16K | **5,661 tok/s** | 5,008 tok/s* | **+13.0%** |
| Prefill 64K | **5,991 tok/s** | 5,298 tok/s* | **+13.1%** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4, `--kv int8`): structured decode breaks **700 tok/s** (**700.4 tok/s** on final binary) and 64K prefill hits **5,991 tok/s** (+1.1% vs v1.3.0); composite (**429.5 tok/s**) and prose (**182.6 tok/s**, +11.1% vs v1.3.0) beat both same-card stock v0.12 and 70 W PCIe 5.0 ×8 upstream v0.7.3 (310.1 / 405.6 tok/s, **+38.5%** / **+72.7%**). \*Prefill 16K/64K baseline shows v1.2.0 on the same card.*</sub>

### Native-Precision MXFP8 SSD Offload & Dual-GPU Coexistence (0.5 GiB RAM, 60W Cap)

| Task | This Engine (v1.4.0) | This Engine (v1.3.0) | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Decode Prose Avg (cool NVMe) | **39.5 tok/s** | 22.8 tok/s | **+73.1%** (same-script A/B) |
| Decode Prose Peak (cool NVMe) | **52.9 tok/s** | 29.0 tok/s | **+82.4%** (NVMe 69–71 °C) |
| Dual-GPU Coexistence Decode | **37.1 tok/s** | 11.5 tok/s | **3.2×** (`-0.03 GiB` cache delta) |
| Prompt 4K (cool NVMe) | **634 tok/s** | 626 tok/s | **+1.3%** (same-script A/B) |
| Prompt 25.6K (cool NVMe) | **1,922 tok/s** | 1,950 tok/s | 19.8 GiB VRAM (+6 experts) |
| Prompt 51.2K Peak | **2,328 tok/s** | 1,847 tok/s | **+26.1%** (buffered hot-set) |
| Host Weight RAM / Cache Delta | **0.5 GiB** | 0.5 GiB | **-0.08 GiB** OS page cache |

<sub>*Measured head-to-head on the same 128 GiB UMA host (4,533 SSD experts, 19.8 GiB VRAM, 0.5 GiB host weight RAM): `O_DIRECT` remains active on prefill, `DecodeReadQueue` VRAM promotions, and pressure restores while buffered mmap preserves the ~200 MiB hot decode working set in RAM — lifting cool-NVMe decode **+73.1%** (22.8 → **39.5 tok/s** avg, 29.0 → **52.9 tok/s** peak) while keeping OS page-cache delta negative (**-0.08 GiB** solo, **-0.03 GiB** dual-GPU coexistence).*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This&nbsp;Engine&nbsp;(v1.4.0)** | 1×&nbsp;60W | NVFP4&nbsp;auto | **429.5&nbsp;tok/s** | 700.4 struct · 5,991 PP64K · 362.4 2×75K |
| **This&nbsp;Engine&nbsp;(v1.4.0)** | 1×&nbsp;60W | NVFP4&nbsp;DF2 | **282.1&nbsp;tok/s** | 6,545 PP100K · 396.4 2×75K · 0.30 s vis |
| **This&nbsp;Engine&nbsp;(v1.4.0)** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **39.5&nbsp;tok/s** | 52.9 pk · 37.1 coexist · -0.08 GiB cache |
| [Upstream&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Upstream&nbsp;Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2026-12-31.*</sub>

---

## Key Optimizations

- **Zero-Latency Hybrid `DFlash-2 ↔ MTP` Arbiter & Spare-Row 2nd Choice:** Verifies a second DFlash-2 candidate in a spare row on both `int8` and `nvfp4` KV, flushes `DeferredTapRing::spills()` before wrap so DFlash-2 keeps its CUDA graph intact across long MTP runs, and uses pooled `RateLead` yield gating — lifting `auto` code **+3.4%** (270.0 tok/s), C2 server decode **+9.1%** (295.7 tok/s), `auto` 2×75K **+10.2%** (362.4 tok/s), and `dflash2` 2×75K **+18.2%** (396.4 tok/s).
- **SM 12.0a Kernel Tightening & -94 Local Stack Frames Eliminated:** Fuses route, plan, activation row pack, and shared-expert gating into one launch on the single-card tail, tightens `hc_fp8_mix` decode (64-thread `down_small` direct `cp.async`, preloaded `up` weights before PDL wait, `__reduce_max_sync`), and removes **94 spilling kernels** (`400 → 306` STACK, **-56.2%** stack bytes, **0** LOCAL spills) — pushing structured decode past **700.4 tok/s** and 64K prefill to **5,991 tok/s**.
- **Hot-Set Buffered Decode + Paced `O_DIRECT` VRAM Promotions & Pressure Yielding:** Keeps `O_DIRECT` on prefill, `DecodeReadQueue` VRAM promotions, and SmallTide-adapted `VramPressureController` restores while preserving the ~200 MiB hot MXFP8 decode working set in RAM — lifting cool-NVMe MXFP8 SSD decode **+73.1%** (**39.5 tok/s** avg / **52.9 tok/s** peak) and dual-GPU coexistence decode **3.2×** (**37.1 tok/s**, `-0.03 GiB` cache delta).
- **Host Serving & Tokenizer Fast Paths:** Memoizes space runs in the BPE tokenizer, fuses UTF-8 prompt length and boundary checks, and parses serving token IDs in place on newly read bytes.
- **Full Silicon Verification:** **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity (`nvfp4` + `int8`), **26/26 GPU kernel parity tests PASS**, **243/243 CPU CTests PASS (0 skipped)**, GPU vision (**0.30–0.31 s**), Tools & Reasoning PASS, 100K & 2×75K needles PASS.

---

## Quick Start (Podman / Docker)

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), NVIDIA Container Toolkit / CDI, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build the rootless-ready SM 12.0a container image (Podman or Docker)
podman build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.4.0 .
# docker build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.4.0 .

# 2. Serve NVFP4 with rootless Podman (default --drafter auto: hybrid DFlash-2 <-> MTP)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.4.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 3. Same with Docker (or swap model to Qwen4-35B-A3B-MXFP8.basalt --kv int8 --ram-reserve-mib 87040 for 0.5 GiB RAM SSD offload)
docker run --rm -it --gpus all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro -v /path/to/data:/data \
  --entrypoint basalt basalt-qwen4-sff:v1.4.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080
```

<details>
<summary>Native build without containers (CMake 3.30+ / CUDA 13.3+)</summary>

```bash
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release && ./bin/basalt doctor
./bin/basalt serve --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 --ple-io direct --vision 0 --port 8080
```
</details>

Query OpenAI (`/v1/chat/completions`), Responses (`/v1/responses`), or Anthropic (`/v1/messages`) endpoints at `http://127.0.0.1:8080`.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (`Copyright (c) 2026 Jesús Gulfo / Basalt Contributors`, MIT License) and adapts `VramPressureController` from [**SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`, MIT License).
- **Model Packs (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) packaged with RadixArk's DFlash-2 drafter at [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting **PwnPeter**, **Jesús Gulfo / Basalt Contributors**, and **Ryan Kojima (SmallTide)**.
