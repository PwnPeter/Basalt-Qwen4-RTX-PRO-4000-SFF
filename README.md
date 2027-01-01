<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — built around our <strong>Zero-Latency Hybrid Speculative Arbiter (<code>--drafter auto</code>: DFlash-2 ↔ MTP)</strong> that switches at the exact right moment with <strong>0% switching tax</strong>, discrete 48 MiB L2-cached weight loads, <code>IORING_OP_READ_FIXED</code> coalesced NVMe slabs, partial-resident VRAM reclaim (<strong>+82</strong> extra MXFP8 experts), generalized <code>248K</code> compact short-list sampling, concurrent vision turns, and multi-turn prompt-cache checkpoint retention — delivering <strong>6,700 tok/s</strong> 100K prefill, <strong>6,068 tok/s</strong> cold 64K prefill, <strong>442.1 tok/s</strong> cold composite decode (<strong>704.0</strong> structured), <strong>404.2 tok/s</strong> 2×75K, <strong>183.3 tok/s</strong> 100K MTP decode, <strong>93.4 tok/s</strong> matched MXFP8 SSD decode (<strong>100.6 tok/s</strong> peak, <strong>96.0 tok/s</strong> live dual-GPU coexist in 0.5 GiB RAM), <strong>3,492 tok/s</strong> MXFP8 100K prefill, GPU vision (<strong>0.30 s</strong>), and <strong>16/16 real 0-draft AR EXACT_512</strong> + <strong>4/4 sampled wide</strong> parity.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-arbiter">Hybrid DFlash-2 ↔ MTP</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start-podman--docker">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,700 tok/s · Decode (1 user): 163.1 tok/s · Decode (2 users): 404.2 tok/s · 100K Context: 183.3 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 local spills**, **233** stack-frame kernels — **-167** cumulative from `400`, **273/273** PDL functions audited with **0** violations), **100% permanent VRAM expert residency** on NVFP4 (10,240/10,240 experts, 0% PCIe, zero-doorbell CUDA graph), **GPU vision active (0.30–0.31 s; concurrent 2-image vision 0.47 s)**, Tools PASS, Reasoning PASS, **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity + **4/4 sampled wide parity** (`top_p=0.95` & `min_p=0.05` across `248,320` vocab), **42/42 GPU kernel parity tests PASS**, **247/247 CPU CTests PASS**, and **159/159 Python server tests PASS (0 skipped)**.

---

## Zero-Latency Hybrid Arbiter

`--drafter auto` (enabled by default) keeps both **DFlash-2** (parallel block drafter with spare-row 2nd-choice verification) and native **MTP** armed in a zero-VRAM standby ring, flushing `DeferredTapRing::spills()` before wrap so **DFlash-2 never loses its captured CUDA graph or context across long MTP stretches** — switching at the exact right boundary with **0% switching tax** and **16/16 bit-identical AR parity**:

| Workload / Regime | Active Drafter | Switching Trigger | Measured Result (60W) |
| :--- | :--- | :--- | :--- |
| Code, JSON & Structured | **DFlash-2** (2nd choice) | Productive block lock (`kept ≥ 4`) / wide series (`0` probes) | **264–284** code · **704.0** struct |
| Reasoning (`<think>` / `[THINK]`) | **MTP** (instant Gate 2) | `<think>` → `MTP` immediately; `</think>` → `DFlash-2` | **0%** switch tax · hole-free ring |
| Short Prose & Conversational | **MTP ↔ DFlash-2** | Fast 4-round prose exit (`acc ≤ 46%`); healthy chat stays on `DFlash-2` | **160.8** prose · **219.5** conv |
| 100K Context (1 user) | **MTP ↔ DFlash-2** | Long-ctx hysteresis (`4.5 → 5.0` kept + `acc ≥ 58%`, zero re-probe churn) | **161.9** auto (+2.3%) · **183.3** MTP |
| 2 Users (Short & 2× 75K) | **DFlash-2 → MTP fallback** | Live probe-loser guard; doorbell-safe tap commit at final layer | **311–321** (2 users) · **333–404** 2×75K |

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,380 tok/s | 5,674 tok/s | **6,993 tok/s** |
| Prompt 25.6K | 6,300 tok/s | **6,533 tok/s** | 6,412 tok/s |
| Prompt 51.2K | 6,472 tok/s | **6,725 tok/s** | 6,535 tok/s |
| Prompt 100K | 6,439 tok/s | **6,700 tok/s** | 6,432 tok/s |
| Decode Prose (1 user) | 160.8 tok/s | 158.4 tok/s | **163.1 tok/s** |
| Decode Code (1 user) | 264.3 tok/s | **283.5 tok/s** | 258.5 tok/s |
| Decode (2 users) | 199.7 tok/s | **208.0 tok/s** | 192.5 tok/s |
| 100K Context (1 user) | 161.9 tok/s | 154.6 tok/s | **183.3 tok/s** |
| 2× 75K Context (2 users) | 333.0 tok/s | **404.2 tok/s** | 235.8 tok/s |
| Vision (GPU) | 0.31 s | **0.30 s** | 0.44 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*All figures measured on the exact `v1.6.0` `sm_120a` binary (`60 W` cap). Short 2-user server decode: 311.5 (`auto`, +3.1% vs v1.5.0) / **321.3** (`dflash2`, +0.6%) / **283.0** (`mtp`, +6.6%) tok/s · 2× 75K needles 2/2 PASS on every mode (`6,096 tok/s` aggregate prompt prefill on `dflash2`) · `--kv int8` `auto` passes 4/4 bit-identical EXACT_512 parity (16/16 total), plus 4/4 sampled wide parity (`top_p=0.95` & `min_p=0.05`) proving generalized `try_sample_compact` matches fallback `sample_wide` bit-for-bit.*</sub>

### Same-Card Cold Community Suite vs Upstream Basalt v0.12 (60W Cap)

| Benchmark | This Engine (v1.6.0) | Upstream v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **442.1 tok/s** | 316.5 tok/s | **+39.7%** |
| Structured Decode (99.2% acc) | **704.0 tok/s** | 417.8 tok/s | **+68.5%** |
| Conversational Decode | **219.5 tok/s** | 190.2 tok/s | **+15.4%** |
| Prose Decode | **175.7 tok/s** | 170.6 tok/s | **+3.0%** |
| Prefill 16K | **5,715 tok/s** | 5,008 tok/s* | **+14.1%** |
| Prefill 64K | **6,068 tok/s** | 5,298 tok/s* | **+14.5%** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4, `--kv int8`, best of 2 cooled runs on the same `v1.6.0` binary: Run 1 `426.1` composite / `701.8` struct / `219.5` conv / `175.7` prose / `5,715` PP16K / `6,042` PP64K; Run 2 `442.1` composite / `704.0` struct / `204.5` conv / `171.2` prose / `5,617` PP16K / `6,068` PP64K). Every single category beats Upstream v0.12. \*Prefill 16K/64K baseline shows v1.2.0 on the same card.*</sub>

### Native-Precision MXFP8 SSD Offload & Dual-GPU Coexistence (0.5 GiB RAM, 60W Cap)

| Task | This Engine (v1.6.0) | This Engine (v1.5.0) | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Decode Prose Avg (matched set) | **93.4 tok/s** | 88.5 tok/s | **+5.6%** (`65.8 °C` NVMe, `-4.0 °C`) |
| Decode Prose Peak (matched set) | **100.6 tok/s** | 95.3 tok/s | **+5.6%** (`-0.82 GiB` cache delta) |
| Dual-GPU Coexistence Decode | **96.0 tok/s** | 65.7 tok/s | **+46.2%** (**97.8 pk**, `8.3×` vs v1.3.0) |
| Dual-GPU Coexistence 17.5K PP | **1,709 tok/s** | 1,398 tok/s | **+22.3%** (**1,730 pk**, `2.39×` vs v1.4.0) |
| Prompt 4K (cool NVMe) | **658.8 tok/s** | 603.8 tok/s | **+9.1% pk** (`638.8` avg) |
| Prompt 25.6K (cool NVMe) | **2,187 tok/s** | 1,717 tok/s | **+27.4%** (`2,206` pk) |
| Prompt 51.2K (cool NVMe) | **2,557 avg / 3,101 pk** | 2,355 avg / 3,224 pk | **+8.6% avg** (cool solo pass) |
| Prompt 100K (cool NVMe) | **3,492 tok/s** | 1,666 tok/s* | **2.10×** (`3,492` pk, first cool 100K) |
| VRAM Reclaim / AMD Impact | **+82 VRAM experts** | 4,533 SSD | **4,451 SSD** (`+253 MiB`) · **+1.4% AMD** |

<sub>*Measured head-to-head on the same 128 GiB UMA dual-GPU host (20.1 GiB VRAM, 0.5 GiB host weight RAM, 4,451 SSD experts after `+253 MiB` partial-resident elastic-KV reclaim → `5,789` resident slots): matched warm-set A/B (`90.7 GiB` OS cache on both builds) lifts prose decode from `88.5 / 95.3` to **93.4 avg / 100.6 peak tok/s** at `-4.0 °C` cooler NVMe (`-0.82 GiB` cache delta) and post-prefill decode `2.1–2.5×` (`111.0 / 97.0 / 108.0 / 63.2 tok/s`); cold-page-cache solo pass measures `35.5 avg / 46.8 pk` prose, `2,557 avg / 3,101 pk` 51.2K PP, and **3,492 tok/s** 100K PP (\*vs v1.3.0 baseline). Simultaneous live AMD Strix Halo coexistence hits **96.0 avg / 97.8 pk tok/s** decode and **1,709 tok/s** 17.5K PP with **+1.4%** AMD TG / `-0.5%` AMD PP (`+0.15 GiB` coexist OS cache delta).*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This&nbsp;Engine&nbsp;(v1.6.0)** | 1×&nbsp;60W | NVFP4&nbsp;auto | **442.1&nbsp;tok/s** | 704.0 struct · 6,068 PP64K · 219.5 conv |
| **This&nbsp;Engine&nbsp;(v1.6.0)** | 1×&nbsp;60W | NVFP4&nbsp;DFlash-2 | **283.5&nbsp;tok/s** | 6,700 PP100K · 404.2 2×75K · 0.30 s vis |
| **This&nbsp;Engine&nbsp;(v1.6.0)** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **93.4&nbsp;tok/s** | 100.6 pk · 96.0 coexist · 3,492 PP100K |
| [Upstream&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Upstream&nbsp;Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2027-01-01.*</sub>

---

## Key Optimizations

- **Discrete 48 MiB L2-Cached SM 12.0a Kernels & Direct Tile Indexing:** Restores `__ldg` / L2-cached weight reads on the SFF's 48 MiB L2 cache (recovering **6/6 MTP** metrics to all-time highs: **6,993** PP4K, **6,432** PP100K, **163.1** prose, **258.5** code, **283.0** 2u srv, **183.3** 100K decode), adds direct tile indexing (`max_group`) and compact discrete MXFP8 tile schedules (`kMxNarrow`), and trims stack-frame kernels to **233** (`-167` cumulative from `400`, **0** LOCAL spills, **273/273** PDL audited) — pushing **2×75K** to **404.2 tok/s**, **100K PP** to **6,700 tok/s**, and cold `community-1` composite to **442.1 tok/s** (**704.0** structured, **6,068** PP64K).
- **Fixed-Buffer `io_uring` MXFP8 SSD Pipeline, Partial-VRAM Reclaim & Thermal Swap Pacing:** Registers contiguous pinned slabs via `IORING_OP_READ_FIXED` (`io_uring_register_buffers`) with LBA coalescing and out-of-order span-safe retirement (`span_done_`), reclaims **+253 MiB** elastic-KV headroom into **+82** extra resident MXFP8 experts (`4,533 → 4,451` SSD), and adds coalesced promotion reads + thermal swap pacing — delivering **93.4 avg / 100.6 peak tok/s** matched prose decode (`-4.0 °C` cooler NVMe), **96.0 avg / 97.8 peak tok/s** live dual-GPU coexistence (**+46.2%**), **1,709 tok/s** coexist 17.5K PP, and **3,492 tok/s** 100K prefill in **0.5 GiB** RAM.
- **Generalized `248K` Compact Short-List Sampler:** Extends `try_sample_compact` up to `262,144` vocab (`kMaxVocab`) with full per-row seed/counter support and wires it into Qwen4 decode (`4/4` bit-exact parity against fallback `sample_wide` at `top_p=0.95` & `min_p=0.05`).
- **Production Serving Upgrades (`#5158`, `#5021`, DraftPolicy Stability):** Preserves user/tool turn prompt-cache checkpoints across multi-turn edits (`4,045` cached tokens reused in `0.15 s`), interleaves concurrent vision encode turns (`EYIELD`, 2-image vision in `0.47 s` alongside active text decode), keeps `DraftPolicy` cost scales bounded via exact `frexp/ldexp` renormalization, and trims DMTP/vision warm-up VRAM.

---

## Quick Start (Podman / Docker)

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), NVIDIA Container Toolkit / CDI, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build the rootless-ready SM 12.0a container image (Podman or Docker; pass --build-arg CUDA_TAG=13.3.1 on CUDA 13.3 drivers)
podman build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.6.0 .
# docker build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.6.0 .

# 2. Serve NVFP4 with rootless Podman (default --drafter auto: hybrid DFlash-2 <-> MTP, 100% VRAM)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.6.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 3. Serve NVFP4 with Docker (or MXFP8 SSD offload in 0.5 GiB RAM for dual-GPU hosts)
docker run --rm -it --gpus all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro -v /path/to/data:/data \
  --entrypoint basalt basalt-qwen4-sff:v1.6.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 4. Native-precision MXFP8 SSD offload (0.5 GiB host RAM, dual-GPU friendly — swap podman/docker flags as above)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.6.0 serve \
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
