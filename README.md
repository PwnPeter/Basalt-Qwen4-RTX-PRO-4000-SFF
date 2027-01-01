<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — built around our <strong>Zero-Latency Hybrid Speculative Arbiter (<code>--drafter auto</code>: DFlash-2 ↔ MTP)</strong> that switches at the exact right moment with <strong>0% switching tax</strong>, <code>0-ULP</code> tile-first <code>ldmatrix.x4</code> QSA prefill &amp; zero-scratch top-k selection with cluster-scope <code>acquire.cluster</code> mbarrier ordering, exact two-stage <code>Q6_K</code> head rescoring, <code>IORING_OP_READ_FIXED</code> coalesced NVMe slabs, and RAM-pressure-safe multi-slot KV park reuse — delivering <strong>6,777 tok/s</strong> 100K prefill, <strong>6,778 tok/s</strong> 51K prefill, <strong>6,138 tok/s</strong> cold 64K prefill, <strong>426.8 tok/s</strong> cold composite decode (<strong>702.4</strong> structured), <strong>284.7 tok/s</strong> code (<strong>276.2</strong> auto), <strong>399.0 tok/s</strong> 2×75K, <strong>182.6 tok/s</strong> 100K MTP decode, <strong>119.9 tok/s</strong> matched MXFP8 SSD decode (<strong>127.9 tok/s</strong> peak, <strong>110.7 tok/s</strong> live dual-GPU coexist in 0.5 GiB RAM), <strong>3,706 tok/s</strong> peak MXFP8 100K prefill, GPU vision (<strong>0.28 s</strong>), and <strong>16/16 real 0-draft AR EXACT_512</strong> + <strong>4/4 sampled wide</strong> parity.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-arbiter">Hybrid DFlash-2 ↔ MTP</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start-podman--docker">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,777 tok/s · Decode (1 user): 160.4 tok/s · Decode (2 users): 399.0 tok/s · 100K Context: 182.6 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 local spills**, **232** stack-frame kernels — **-168** cumulative from `400`, `-5` kernels / `-816 B` in `spill_baseline.txt`, **273/273** PDL functions audited with **0** violations), **100% permanent VRAM expert residency** on NVFP4 (10,240/10,240 experts, 0% PCIe, zero-doorbell CUDA graph, 23,270 MiB VRAM), **GPU vision active (0.28–0.31 s)**, Tools PASS, Reasoning PASS, **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity + **4/4 sampled wide parity** (`top_p=0.95` & `min_p=0.05` across `248,320` vocab), **53/53 GPU kernel parity tests PASS**, **247/247 CPU CTests PASS**, and **3,470 Python server tests PASS (69/69 new & modified tests PASS, 0 skipped)**.

---

## Zero-Latency Hybrid Arbiter

`--drafter auto` (enabled by default) keeps both **DFlash-2** (parallel block drafter with spare-row 2nd-choice verification) and native **MTP** armed in a zero-VRAM standby ring, flushing `DeferredTapRing::spills()` before wrap so **DFlash-2 never loses its captured CUDA graph or context across long MTP stretches** — switching at the exact right boundary with **0% switching tax** and **16/16 bit-identical AR parity**:

| Workload / Regime | Active Drafter | Switching Trigger | Measured Result (60W) |
| :--- | :--- | :--- | :--- |
| Code, JSON & Structured | **DFlash-2** (2nd choice) | Productive block lock (`kept ≥ 4`) / wide series (`0` probes) | **276–285** code · **702.4** struct |
| Reasoning (`<think>` / `[THINK]`) | **MTP** (instant Gate 2) | `<think>` → `MTP` immediately; `</think>` → `DFlash-2` | **0%** switch tax · hole-free ring |
| Short Prose & Conversational | **MTP ↔ DFlash-2** | Fast 4-round prose exit (`acc ≤ 46%`); healthy chat stays on `DFlash-2` | **160.4–167.8** prose · **197.0** conv |
| 100K Context (1 user) | **MTP ↔ DFlash-2** | Long-ctx hysteresis (`4.5 → 5.0` kept + `acc ≥ 58%`, zero re-probe churn) | **161.1** auto · **182.6** MTP |
| 2 Users (Short & 2× 75K) | **DFlash-2 → MTP fallback** | Live probe-loser guard; doorbell-safe tap commit at final layer | **303–315** (2 users) · **333–399** 2×75K |

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,377 tok/s | 5,644 tok/s | **6,754 tok/s** |
| Prompt 25.6K | 6,308 tok/s | **6,516 tok/s** | 6,210 tok/s |
| Prompt 51.2K | 6,528 tok/s | **6,778 tok/s** | 6,473 tok/s |
| Prompt 100K | 6,541 tok/s | **6,777 tok/s** | 6,505 tok/s |
| Decode Prose (1 user) | 155.4 tok/s | 157.3 tok/s | **160.4 tok/s** |
| Decode Code (1 user) | 276.2 tok/s | **284.7 tok/s** | 256.6 tok/s |
| Decode (2 users) | 197.3 tok/s | **207.7 tok/s** | 194.4 tok/s |
| 100K Context (1 user) | 161.1 tok/s | 153.0 tok/s | **182.6 tok/s** |
| 2× 75K Context (2 users) | 333.2 tok/s | **399.0 tok/s** | 296.8 tok/s |
| Vision (GPU) | 0.29 s | **0.28 s** | 0.31 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*All figures measured strictly on the exact `v1.7.0` `sm_120a` binary (`60 W` cap). Head-to-head same-day ABBA vs `v1.6.0` on the same GPU: **+3.8%** 100K PP (`dflash2` `6,533 → 6,777`), **+3.7%** 100K PP (`mtp` `6,275 → 6,505`), **+2.9%** 100K PP (`auto` `6,356 → 6,541`), **+5.5%** 2×75K (`dflash2` `378.3 → 399.0`, `5,913 tok/s` aggregate prompt prefill, 2/2 needles), **+8.8%** 2×75K (`auto` `306.1 → 333.2`, 2/2 needles), and **+2.7% to +3.4%** short 2-user server decode (`303.0` `auto` / **315.1** `dflash2` / **286.9** `mtp` tok/s). `--kv int8` `auto` passes 4/4 bit-identical EXACT_512 parity (16/16 total + 8/8 cross-release bit-exact vs `v1.6.0` AR), plus 4/4 sampled wide parity (`top_p=0.95` & `min_p=0.05`).*</sub>

### Same-Card Cold Community Suite vs Upstream Basalt v0.12 (60W Cap)

| Benchmark | This Engine (v1.7.0) | Upstream v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **426.8 tok/s** | 316.5 tok/s | **+34.8%** |
| Structured Decode (99.2% acc) | **702.4 tok/s** | 417.8 tok/s | **+68.1%** |
| Conversational Decode | **197.0 tok/s** | 190.2 tok/s | **+3.6%** |
| Prose Decode | 167.8 tok/s | **170.6 tok/s** | -1.6% |
| Prefill 16K | **5,636 tok/s** | 5,008 tok/s* | **+12.5%** |
| Prefill 64K | **6,138 tok/s** | 5,298 tok/s* | **+15.9%** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4, `--kv int8`, best of 2 cooled runs on the exact `v1.7.0` binary: Run 1 `426.8` composite / `702.4` struct / `183.4` conv / `166.5` prose / `5,636` PP16K / `6,138` PP64K; Run 2 `424.9` composite / `701.6` struct / `197.0` conv / `167.8` prose / `5,605` PP16K / `6,116` PP64K). Same-day interleaved ABBA mean vs `v1.6.0` ref (`420.3` composite, `6,050` PP64K): **+1.3%** composite (`425.9`) and **+1.3%** PP64K (`6,127`, new peak `6,138`). \*Prefill 16K/64K baseline shows v1.2.0 on the same card.*</sub>

### Native-Precision MXFP8 SSD Offload & Dual-GPU Coexistence (0.5 GiB RAM, 60W Cap)

| Task | This Engine (v1.7.0) | v1.6.0 (Same-Day Ref) | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Decode Prose Avg (matched set) | **119.9 tok/s** | 112.4 tok/s | **+6.7%** (`60.9 °C` NVMe, `-5.9 °C`) |
| Decode Prose Peak (matched set) | **127.9 tok/s** | 115.3 tok/s | **+10.9%** (lossless default) |
| Dual-GPU Coexistence Decode | **110.7 tok/s** | 96.0 tok/s* | **+15.3%** (**136.4 pk**, `9.6×` vs v1.3.0) |
| Dual-GPU Coexistence 17.5K PP | **1,124 tok/s** | 1,101 tok/s (solo) | **+2.1%** vs solo (`-1.2%` AMD PP) |
| Prompt 25.6K (matched set) | **2,314 tok/s** | 2,274 tok/s | **+1.8%** (`2,334` pk; `2,212` cool solo) |
| Prompt 51.2K | **3,222 avg / 3,434 pk** | 2,557 avg* / 3,331 pk | **+26.0% solo** · **+3.1% pk** |
| Prompt 100K (matched set) | **3,261 avg / 3,706 pk** | 3,153 avg / 3,661 pk | **+3.4% avg** · **+1.2% pk** |
| VRAM Residency / NVMe Temp | **5,789 VRAM / 4,451 SSD** | 5,789 VRAM / 4,451 SSD | **`-5.9 °C`** cooler (`+0.52 GiB` coexist) |

<sub>*Measured head-to-head on the same 128 GiB UMA dual-GPU host (20.1 GiB VRAM, 0.5 GiB host weight RAM, 4,451 SSD experts, lossless default `--route-tail-skip 0`): matched-cache A/B (`93–94 GiB` OS cache) lifts prose decode from `112.4 / 115.3` to **119.9 avg / 127.9 peak tok/s** at `-5.9 °C` cooler NVMe (`60.9 °C` vs `66.8 °C`), and 100K prefill to **3,261 avg / 3,706 peak tok/s** (`+3.4%` avg). Cool solo pass measures `60.9 avg / 76.3 pk` prose, `645.9 avg / 661.2 pk` 4K PP, `2,212` 25.6K PP, and **3,222 avg / 3,234 pk** 51.2K PP (`+26.0%` vs `v1.6.0` solo `2,557`). Live simultaneous AMD Strix Halo coexistence hits **110.7 avg / 136.4 peak tok/s** decode (`+15.3%` vs `v1.6.0`\* `96.0`) and **1,124 tok/s** 17.5K PP (`-1.2%` AMD PP / `-3.7%` AMD TG, `+0.52 GiB` OS cache delta). Optional lossy flag `--route-tail-skip 3` (strictly OFF by default, `0`) measures `121.7 avg / 125.7 pk tok/s` on warm MXFP8 SSD prose.*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This&nbsp;Engine&nbsp;(v1.7.0)** | 1×&nbsp;60W | NVFP4&nbsp;auto | **426.8&nbsp;tok/s** | 702.4 struct · 6,138 PP64K · 197.0 conv |
| **This&nbsp;Engine&nbsp;(v1.7.0)** | 1×&nbsp;60W | NVFP4&nbsp;DFlash-2 | **284.7&nbsp;tok/s** | 6,777 PP100K · 399.0 2×75K · 0.28 s vis |
| **This&nbsp;Engine&nbsp;(v1.7.0)** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **119.9&nbsp;tok/s** | 127.9 pk · 110.7 coexist · 3,706 pk PP100K |
| [Upstream&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Upstream&nbsp;Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2027-01-01.*</sub>

---

## Key Optimizations

- **`0-ULP` Tile-First `ldmatrix.x4` QSA Prefill & Zero-Scratch Top-K (`#5027`):** Reorders `qsa_stream` grids tile-first (`dim3(tiles, stripes)`) for 48 MiB L2 key reuse past `128K` context, widens `block_scores_bf16_kernel` (`BF_QT 32 → 128`) with bank-conflict-free `ldmatrix.x4`, replaces partitioned radix select+merge with single-CTA zero-scratch `select_single_kernel`/`select_stream_kernel` (capped to `24 MiB` L2 score windows, removing `4` stack-spilling kernels / `-776 B` in `spill_baseline.txt`), and hardens radix fallback synchronization — lifting **100K PP to 6,777 tok/s** (`+3.8%`), **51K PP to 6,778 tok/s**, **cold 64K PP to 6,138 tok/s**, and **2×75K to 399.0 tok/s** (`+5.5%` on `dflash2`, `+8.8%` on `auto`) with **0-ULP exact parity**.
- **Cluster-Scope `acquire.cluster` Mbarrier, Discrete `device_copy` Sync (`#5759`) & Exact Two-Stage `Q6_K` Head (`#5763`):** Fixes cross-CTA acquire ordering in `block_topk_cluster_kernel` (`mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64`), synchronizes pageable H2D copies on discrete GPUs (`device_copy_test`), and transparently re-runs the exact `Q6_K` head for grammar redraws, logprobs, and logit copies while preserving our generalized `248K` `try_sample_compact` short-list sampler (`4/4` bit-exact wide parity).
- **Fixed-Buffer `io_uring` MXFP8 SSD Pipeline, Opt-In SSD `--route-tail-skip` & Cooler NVMe:** Combines `IORING_OP_READ_FIXED` contiguous pinned slabs, `+82` reclaimed VRAM experts (`4,451` SSD), and thermal swap pacing — reaching **119.9 avg / 127.9 peak tok/s** matched prose (`+6.7%` at **`-5.9 °C`** cooler NVMe), **110.7 avg / 136.4 peak tok/s** live dual-GPU coexistence (`+15.3%`), and **3,706 peak tok/s** 100K prefill in **0.5 GiB** RAM, while eliminating a `40 B` spill in `route_tail_skip_kernel` (`232` stack-frame kernels on CUDA 13.3, `-168` cumulative, `0` LOCAL spills, `273/273` PDL audited; `--route-tail-skip` remains strictly OFF `default=0`).
- **Production Serving Hardening (`#5512`, `#5266`, `#5749`, `#5741`):** Reuses retained host KV cell buffers across multi-slot parks with RAM-pressure-safe prefix clamping and post-admission copy retry, skips redundant packed drafts on committed suffix copies, hardens integer/UTF-16 JSON & BPE parsing, enforces long-request and vision turn fairness (`0.28–0.29 s` GPU vision), cleans leftover vision scratch directories under lock, and bounds control-body read deadlines.

---

## Quick Start (Podman / Docker)

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), NVIDIA Container Toolkit / CDI, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build the rootless-ready SM 12.0a container image (Podman or Docker; pass --build-arg CUDA_TAG=13.3.1 on CUDA 13.3 drivers)
podman build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.7.0 .
# docker build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.7.0 .

# 2. Serve NVFP4 with rootless Podman (default --drafter auto: hybrid DFlash-2 <-> MTP, 100% VRAM)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.7.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 3. Serve NVFP4 with Docker (or MXFP8 SSD offload in 0.5 GiB RAM for dual-GPU hosts)
docker run --rm -it --gpus all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro -v /path/to/data:/data \
  --entrypoint basalt basalt-qwen4-sff:v1.7.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 4. Native-precision MXFP8 SSD offload (0.5 GiB host RAM, dual-GPU friendly — swap podman/docker flags as above)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.7.0 serve \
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

- **Engine Upstream:** Built upon [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (`Copyright (c) 2026 Jesús Gulfo / Basalt Contributors`, MIT License), adapts `VramPressureController` from [**SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`, MIT License), and draws cluster-scope `mbarrier` acquire ordering (`qsa_select_cluster.cuh`) from [**sgl-project/sglang**](https://github.com/sgl-project/sglang) (Apache License 2.0).
- **Model Packs (not included):** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) packaged with RadixArk's DFlash-2 drafter at [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: retain `LICENSE` and `NOTICE` crediting **PwnPeter**, **Jesús Gulfo / Basalt Contributors**, **Ryan Kojima (SmallTide)**, and **SGLang Contributors**.
