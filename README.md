<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — built around our <strong>Zero-Latency Hybrid Speculative Arbiter (<code>--drafter auto</code>: DFlash-2 ↔ MTP)</strong> that switches at the exact right moment with <strong>0% switching tax</strong>, hole-free <code>DeferredTapRing::spills()</code> context preservation, spare-row 2nd-choice verification, and long-context hysteresis — delivering <strong>6,589 tok/s</strong> 100K prefill, <strong>6,022 tok/s</strong> cold 64K prefill, <strong>284.9 tok/s</strong> code, <strong>319.3 tok/s</strong> 2-user decode, <strong>61.2 tok/s</strong> cool-NVMe MXFP8 SSD decode (<strong>79.1 tok/s</strong> peak, <strong>+55%</strong>, <strong>65.7 tok/s</strong> live dual-GPU coexist in 0.5 GiB RAM), <strong>3,224 tok/s</strong> MXFP8 51K prefill, GPU vision (<strong>0.29 s</strong>), and <strong>16/16 real 0-draft AR EXACT_512</strong> parity.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-arbiter">Hybrid DFlash-2 ↔ MTP</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start-podman--docker">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,589 tok/s · Decode (1 user): 159.1 tok/s · Decode (2 users): 381.1 tok/s · 100K Context: 175.0 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 local spills**, **-71** more stack-frame kernels vs v1.4.0: `306 → 235`, **-165** cumulative from `400`, **-20.5%** stack bytes), **100% permanent VRAM expert residency** on NVFP4 (10,240/10,240 experts, 0% PCIe, zero-doorbell CUDA graph), **GPU vision active (0.29–0.31 s)**, Tools PASS, Reasoning PASS, **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity (`auto`, `dflash2`, `mtp` on `nvfp4` KV + `auto` on `int8` KV), **37/37 GPU kernel parity tests PASS**, and **243/243 CPU CTests PASS (0 skipped)**.

---

## Zero-Latency Hybrid Arbiter

`--drafter auto` (enabled by default) keeps both **DFlash-2** (parallel block drafter with spare-row 2nd-choice verification) and native **MTP** armed in a zero-VRAM standby ring, flushing `DeferredTapRing::spills()` before wrap so **DFlash-2 never loses its captured CUDA graph or context across long MTP stretches** — switching at the exact right boundary with **0% switching tax** and **16/16 bit-identical AR parity**:

| Workload / Regime | Active Drafter | Switching Trigger | Measured Result (60W) |
| :--- | :--- | :--- | :--- |
| Code, JSON & Structured | **DFlash-2** (2nd choice) | Productive block lock (`kept ≥ 4`) / wide series (`0` probes) | **274–285** code · **698.0** struct |
| Reasoning (`<think>` / `[THINK]`) | **MTP** (instant Gate 2) | `<think>` → `MTP` immediately; `</think>` → `DFlash-2` | **0%** switch tax · hole-free ring |
| Short Prose & Conversational | **MTP ↔ DFlash-2** | Fast 4-round prose exit (`acc ≤ 46%`); healthy chat stays on `DFlash-2` | **159.0** prose · **204.7** conv |
| 100K Context (1 user) | **MTP ↔ DFlash-2** | Long-ctx hysteresis (`4.5 → 5.0` kept + `acc ≥ 58%`, zero re-probe churn) | **158.3** auto (+2.9%) · **175.0** MTP |
| 2 Users (Short & 2× 75K) | **DFlash-2 → MTP fallback** | Live probe-loser guard; doorbell-safe tap commit at final layer | **302–319** (2 users) · **358–381** 2×75K |

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,345 tok/s | 5,617 tok/s | **6,731 tok/s** |
| Prompt 25.6K | 6,234 tok/s | **6,479 tok/s** | 6,180 tok/s |
| Prompt 51.2K | 6,492 tok/s | **6,740 tok/s** | 6,286 tok/s |
| Prompt 100K | 6,328 tok/s | **6,589 tok/s** | 6,021 tok/s |
| Decode Prose (1 user) | 159.0 tok/s | **159.1 tok/s** | 156.2 tok/s |
| Decode Code (1 user) | 273.7 tok/s | **284.9 tok/s** | 246.4 tok/s |
| Decode (2 users) | 195.2 tok/s | **208.4 tok/s** | 185.6 tok/s |
| 100K Context (1 user) | 158.3 tok/s | 151.9 tok/s | **175.0 tok/s** |
| 2× 75K Context (2 users) | 357.5 tok/s | **381.1 tok/s** | 298.6 tok/s |
| Vision (GPU) | 0.31 s | **0.29 s** | 0.31 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*All figures measured on the exact `v1.5.0` `sm_120a` binary (`60 W` cap). Short 2-user server decode: 302.1 (`auto`, +2.2% vs v1.4.0) / **319.3** (`dflash2`, +4.3%) / 265.5 (`mtp`) tok/s · 2× 75K needles 2/2 PASS on every mode (`5,970 tok/s` aggregate prompt prefill on `dflash2`) · `--kv int8` `auto` also passes 4/4 bit-identical EXACT_512 parity against 0-draft AR (16/16 total).*</sub>

### Same-Card Cold Community Suite vs Upstream Basalt v0.12 (60W Cap)

| Benchmark | This Engine (v1.5.0) | Upstream v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **415.7 tok/s** | 316.5 tok/s | **+31.3%** |
| Structured Decode (99.2% acc) | **698.0 tok/s** | 417.8 tok/s | **+67.1%** |
| Conversational Decode | **204.7 tok/s** | 190.2 tok/s | **+7.6%** |
| Prose Decode | **164.7 tok/s** | 170.6 tok/s | -3.5% |
| Prefill 16K | **5,674 tok/s** | 5,008 tok/s* | **+13.3%** |
| Prefill 64K | **6,022 tok/s** | 5,298 tok/s* | **+13.7%** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4, `--kv int8`): 64K prefill breaks **6,000 tok/s** (**6,022 tok/s**, +0.5% vs v1.4.0) and conversational hits **204.7 tok/s** (+0.9% vs v1.4.0); note `community-1` seeds conversational/prose sampling from the clock, introducing normal per-run prose acceptance variance. \*Prefill 16K/64K baseline shows v1.2.0 on the same card.*</sub>

### Native-Precision MXFP8 SSD Offload & Dual-GPU Coexistence (0.5 GiB RAM, 60W Cap)

| Task | This Engine (v1.5.0) | This Engine (v1.4.0) | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Decode Prose Avg (cool NVMe) | **61.2 tok/s** | 39.5 tok/s | **+55.0%** (`2.69×` vs v1.3.0) |
| Decode Prose Peak (cool NVMe) | **79.1 tok/s** | 52.9 tok/s | **+49.5%** (NVMe 70.8 °C) |
| Dual-GPU Coexistence Decode | **65.7 tok/s** | 37.1 tok/s | **+77.0%** (**75.0 pk**, `5.7×` vs v1.3.0) |
| Dual-GPU Coexistence 17.5K PP | **1,398 tok/s** | 714 tok/s | **+95.9%** (**1,806 pk** / `2.53×`) |
| Prompt 4K (cool NVMe) | **672.8 tok/s** | 634 tok/s | **+6.1%** (cool pass) |
| Prompt 25.6K (cool NVMe) | **2,193 tok/s** | 1,922 tok/s | **+14.1%** (2,206 pk) |
| Prompt 51.2K (cool NVMe) | **2,355 avg / 3,224 pk** | 1,270 avg / 2,328 pk | **+85.4% avg / +38.5% pk** |
| Coexist OS Cache / AMD Impact | **+0.01 GiB / +1.6% AMD** | -0.03 GiB | **0.00 GiB RAM delta**, zero AMD slowdown |

<sub>*Measured head-to-head on the same 128 GiB UMA dual-GPU host (4,533 SSD experts, 19.8 GiB VRAM, 0.5 GiB host weight RAM) simultaneously with live AMD Strix Halo inference: `PrefillDirectReader` fixed-file `io_uring` + LBA-sorted lookahead lifts MXFP8 SSD prefill up to **3,224 tok/s**, while strict dual-GPU swap capping, buffered hot-set decode, and LBA-ordered `PromotionRing` promotions push cool-NVMe decode to **61.2 tok/s** avg (**79.1 tok/s** peak) and simultaneous dual-GPU decode to **65.7 tok/s** (**75.0 tok/s** peak) with **+1.6%** AMD throughput (zero degradation).*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This&nbsp;Engine&nbsp;(v1.5.0)** | 1×&nbsp;60W | NVFP4&nbsp;auto | **415.7&nbsp;tok/s** | 698.0 struct · 6,022 PP64K · 204.7 conv |
| **This&nbsp;Engine&nbsp;(v1.5.0)** | 1×&nbsp;60W | NVFP4&nbsp;DFlash-2 | **284.9&nbsp;tok/s** | 6,589 PP100K · 319.3 (2u) · 0.29 s vis |
| **This&nbsp;Engine&nbsp;(v1.5.0)** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **61.2&nbsp;tok/s** | 79.1 pk · 65.7 coexist · 3,224 PP51K |
| [Upstream&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Upstream&nbsp;Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2026-12-31.*</sub>

---

## Key Optimizations

- **Async `io_uring` MXFP8 SSD Prefill & Dual-GPU Safe Promotion Pipeline:** Adds lock-free sliding-window `PrefillDirectReader` (`io_uring` fixed-file `O_DIRECT`) + LBA-sorted lookahead + MXFP8 scratch trimming + aimed loan returns + double-buffered LBA-ordered `PromotionRing`, while preserving buffered mmap hot-set decode and strict dual-GPU swap caps — lifting MXFP8 SSD decode **+55%** (**61.2 tok/s** avg / **79.1 tok/s** peak), simultaneous dual-GPU decode **+77%** (**65.7 tok/s** / **75.0 pk**, **+1.6%** AMD), and 51.2K prefill up to **3,224 tok/s** in **0.5 GiB** RAM.
- **SM 12.0a Kernel Tightening (-71 More Stack Frames, Scoped `L2::evict_first`, PDL Coherence):** Cuts `STACK > 0` kernels from `306 → 235` (**-23.2%**, **0** LOCAL spills, **-165** cumulative from `400`) via `const __grid_constant__` descriptors, shared-memory staging, and unrolled reductions; adds scoped 16-byte `cp.async.cg.L2::cache_hint` & `__ldcs` strictly on cold streaming weights and fixes coherent activation loads across PDL boundaries — lifting NVFP4 `dflash2` code to **284.9 tok/s**, 51.2K prefill to **6,740 tok/s**, 100K prefill to **6,589 tok/s**, cold 64K prefill to **6,022 tok/s**, and 2-user decode to **319.3 tok/s** (+4.3%).
- **Zero-Latency Hybrid Arbiter Refinements & Doorbell AB-BA Deadlock Fix:** Adds long-context hysteresis (`4.5 → 5.0` kept + `acc ≥ 58%`), live probe-loser guards, and healthy conversational protection (`auto` prose **159.0**, code **273.7**, 100K **158.3**, 2-user **302.1**, conv **204.7**), and eliminates a latent doorbell AB-BA deadlock by scheduling DFlash-2 tap commits at the final layer on doorbell graphs (`!ar_on()`).
- **Full Silicon Verification:** **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity (`nvfp4` + `int8`), **37/37 GPU kernel parity tests PASS**, **243/243 CPU CTests PASS (0 skipped)**, GPU vision (**0.29–0.31 s**), Tools & Reasoning PASS, 100K & 2×75K needles PASS.

---

## Quick Start (Podman / Docker)

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), NVIDIA Container Toolkit / CDI, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build the rootless-ready SM 12.0a container image (Podman or Docker; pass --build-arg CUDA_TAG=13.3.1 on CUDA 13.3 drivers)
podman build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.5.0 .
# docker build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.5.0 .

# 2. Serve NVFP4 with rootless Podman (default --drafter auto: hybrid DFlash-2 <-> MTP, 100% VRAM)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.5.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 3. Serve NVFP4 with Docker (or MXFP8 SSD offload in 0.5 GiB RAM for dual-GPU hosts)
docker run --rm -it --gpus all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro -v /path/to/data:/data \
  --entrypoint basalt basalt-qwen4-sff:v1.5.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 4. Native-precision MXFP8 SSD offload (0.5 GiB host RAM, dual-GPU friendly — swap podman/docker flags as above)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.5.0 serve \
  --model /models/Qwen4-35B-A3B-MXFP8.basalt --kv int8 --max-context 163840 \
  --ple-io direct --ram-reserve-mib 87040 --vision 0 --host 0.0.0.0 --port 8080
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
