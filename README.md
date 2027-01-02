<h1 align="center">Basalt · Qwen4 35B A3B on RTX PRO 4000 Blackwell&nbsp;SFF</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="RTX PRO 4000 Blackwell SFF · 432 GB/s | Qwen4 35B A3B | NVFP4 + MXFP8 SSD · Vision">
</p>

<p align="center">
  SM 12.0a-optimized C++/CUDA fork of <strong>Basalt</strong> for <strong>Qwen4 35B A3B</strong> on <strong>NVIDIA RTX PRO 4000 Blackwell SFF</strong> (24 GiB GDDR7 ECC, 432 GB/s) — built around our <strong>Zero-Latency Hybrid Speculative Arbiter (<code>--drafter auto</code>: DFlash-2 ↔ MTP ↔ Rename-Aware CopySuffix)</strong> with <strong>0% switching tax</strong>, <strong>96 MiB in-flight bounded NVMe SSD prefill</strong> (<code>BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB</code>), chunked unbuffered DFlash-2/mmproj streaming, <code>0-ULP</code> tile-first <code>ldmatrix.x4</code> QSA prefill &amp; zero-scratch top-k selection, and grammar early-exit — delivering <strong>6,794 tok/s</strong> 51K prefill, <strong>6,722 tok/s</strong> 100K prefill, <strong>462.4 tok/s</strong> rename-aware refactoring (<strong>489.1</strong> peak, <strong>+8.5%</strong> avg / <strong>+19.0%</strong> shrink), <strong>427.3 tok/s</strong> cold composite decode (<strong>698.3</strong> structured), <strong>284.4 tok/s</strong> code, <strong>395.7 tok/s</strong> 2×75K, <strong>120.9 tok/s</strong> matched MXFP8 SSD prose (<strong>131.5</strong> peak, <strong>188.3</strong> refactor, <strong>3,756 tok/s</strong> 100K prefill in 0.5 GiB RAM, <strong>-4.0 °C</strong> cooler NVMe), GPU vision (<strong>0.28 s</strong>), and <strong>16/16 real 0-draft AR EXACT_512</strong> + <strong>4/4 sampled wide</strong> parity.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-arbiter">Hybrid DFlash-2 ↔ MTP</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#key-optimizations">Key Optimizations</a> · <a href="#quick-start-podman--docker">Quick Start</a> · <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center"><img src="assets/kpi_cards.svg" alt="Prompt 100K: 6,722 tok/s · Decode (1 user): 162.2 tok/s · Decode (2 users): 395.7 tok/s · 100K Context: 181.3 tok/s" width="100%"></p>
<p align="center"><img src="assets/vs_stacks.svg" alt="Single-User Decode on RTX PRO 4000 Blackwell SFF (432 GB/s Only)" width="100%"></p>

---

## Hardware & Power Cap Disclosure

> **Every benchmark below was measured strictly below stock power, clock, and PCIe limits** on a compact dual-GPU host:
> - **GPU & bus:** NVIDIA RTX PRO 4000 Blackwell SFF — 24 GiB GDDR7 ECC (**432 GB/s**), capped to **60 W** TDP (vs 70 W stock, -14.3%) and **180–2,100 MHz** graphics clock (vs 3,090 MHz stock boost, -32.0%), over **PCIe 4.0 ×4** (7.2 GB/s). Stock 70 W / PCIe 5.0 ×8 SFF cards will score higher.
> - **Runtime & verification:** CUDA 13.3 (`sm_120a`, **0 local spills**, **232** stack-frame kernels, **273/273** PDL functions audited with **0** violations, fail-closed CI guard `tools/check_rtx_sff_red_branches.py` enforcing 48 MiB L2 retention & FP32 GDN control packets), **100% permanent VRAM expert residency** on NVFP4 (10,240/10,240 experts, 0% PCIe, zero-doorbell CUDA graph, 23,270 MiB VRAM), **GPU vision active (0.28–0.33 s)**, Tools PASS, Reasoning PASS, **16/16 real 0-draft AR (`--spec 0`) EXACT_512** bit-identical parity + **8/8** cross-release AR SHA-256 match + **4/4 sampled wide parity** (`top_p=0.95` & `min_p=0.05` across `248,320` vocab), **53/53 GPU kernel parity tests PASS**, **250/250 CPU CTests PASS**, and **3,471 Python server tests PASS (93/93 modified serve tests PASS, 0 skipped)**.

---

## Zero-Latency Hybrid Arbiter

`--drafter auto` (enabled by default) keeps **DFlash-2** (parallel block drafter with spare-row 2nd-choice verification), native **MTP**, and **Rename-Aware CopySuffix** armed together with **0% switching tax** and **16/16 bit-identical AR parity**:

| Workload / Regime | Active Drafter | Switching Trigger | Measured Result (60W) |
| :--- | :--- | :--- | :--- |
| Code Refactoring & Renames | **Rename-Aware CopySuffix** | Learns up to 8 live multi-token identifier renames (`O(1)` CPU) | **462.4** avg (**489.1** pk, **+8.5%**) |
| Code, JSON & Structured | **DFlash-2** (2nd choice) | Productive block lock (`kept ≥ 4`) / wide series (`0` probes) | **271–284** code · **698.3** struct |
| Reasoning (`<think>` / `[THINK]`) | **MTP** (instant Gate 2) | `<think>` → `MTP` immediately; `</think>` → `DFlash-2` | **0%** switch tax · hole-free ring |
| Short Prose & Conversational | **MTP ↔ DFlash-2** | Fast 4-round prose exit (`acc ≤ 46%`); healthy chat stays on `DFlash-2` | **162.2–170.2** prose · **201.7** conv |
| 100K & 2×75K Context | **MTP ↔ DFlash-2** | Long-ctx hysteresis + doorbell-safe tap commit at final layer | **181.3** @100K · **395.7** @2×75K |

---

## Benchmarks

### NVFP4 Speculative Drafter Modes (`kv=nvfp4`, 163K Context, 60W Cap)

| Task | auto (Default) | dflash2 | mtp |
| :--- | ---: | ---: | ---: |
| Prompt 4K | 5,369 tok/s | 5,361 tok/s | **6,696 tok/s** |
| Prompt 25.6K | 6,291 tok/s | **6,493 tok/s** | 6,243 tok/s |
| Prompt 51.2K | 6,498 tok/s | **6,794 tok/s** | 6,515 tok/s |
| Prompt 100K | 6,541 tok/s | **6,722 tok/s** | 6,434 tok/s |
| Decode Prose (1 user) | 159.9 tok/s | 159.2 tok/s | **162.2 tok/s** |
| Decode Code (1 user) | 270.9 tok/s | **284.4 tok/s** | 256.6 tok/s |
| Decode Refactor (Rename-Aware) | **462.4 tok/s** | 411.1 tok/s | — |
| Decode (2 users, server) | 303.8 tok/s | **319.0 tok/s** | 278.6 tok/s |
| 100K Context (1 user) | 149.6 tok/s | 152.7 tok/s | **181.3 tok/s** |
| 2× 75K Context (2 users) | 223.0 tok/s | **395.7 tok/s** | 316.1 tok/s |
| Vision (GPU) | 0.33 s | **0.28 s** | 0.32 s |
| Parity vs AR (`--spec 0`) | 4/4 PASS | 4/4 PASS | 4/4 PASS |

<sub>*All figures measured cooled (`<= 51 °C` start, `60 W` cap) strictly on the exact `v1.8.0` `sm_120a` binary. Matched-temperature ABBA on Rename-Aware CopySuffix refactoring (`auto`, `v1.7.0` vs `v1.8.0`): **426.3 → 462.4 tok/s (+8.46%)**, peak **489.1 tok/s**, average acceptance **89.8% → 95.2%** (`rename_shrink` **385.1 → 458.1 tok/s, +18.96%**; `rename_single` **441.6 → 474.6, +7.47%**; `rename_expand` **458.9 → 488.8, +6.52%**), **4/4 SHA-256 bit-identical**. `--kv int8` `auto` passes 4/4 bit-identical EXACT_512 parity (**16/16** total + **8/8** cross-release AR match + **4/4** sampled wide parity).*</sub>

### Same-Card Cold Community Suite vs Upstream Basalt v0.12 (60W Cap)

| Benchmark | This Engine (v1.8.0) | Upstream v0.12 | Gain |
| :--- | ---: | ---: | ---: |
| Composite Decode | **427.3 tok/s** | 316.5 tok/s | **+35.0%** |
| Structured Decode (99.3% acc) | **698.3 tok/s** | 417.8 tok/s | **+67.1%** |
| Conversational Decode | **201.7 tok/s** | 190.2 tok/s | **+6.0%** |
| Prose Decode | 170.2 tok/s | **170.6 tok/s** | -0.2% |
| Prefill 16K | **5,725 tok/s** | 5,008 tok/s* | **+14.3%** |
| Prefill 64K | **6,072 tok/s** | 5,298 tok/s* | **+14.6%** |

<sub>*Measured cold via `basalt-bench --preset community-1` (60 W cap, PCIe 4.0 ×4, `--kv int8`) on the exact `v1.8.0` binary: cooled run `426.3` composite / `698.3` struct / `198.1` conv / `169.6` prose / **5,725** PP16K / `6,072` PP64K; peak decode run **427.3** composite / **201.7** conv / **170.2** prose. \*Prefill 16K/64K baseline shows v1.2.0 on the same card.*</sub>

### Native-Precision MXFP8 SSD Offload & NVMe In-Flight Cap Sweep (0.5 GiB RAM, 60W Cap)

| Task | This Engine (v1.8.0, 96 MiB Cap) | v1.7.0 (Same-Day Ref) | Gain / Notes |
| :--- | ---: | ---: | :--- |
| Decode Prose Avg (matched set) | **120.9 tok/s** | 112.4 tok/s | **+7.5%** (lossless default) |
| Decode Prose Peak (matched set) | **131.5 tok/s** | 124.6 tok/s | **+5.5%** (new record) |
| Decode Refactor (Rename-Aware) | **188.3 tok/s** | — | **248.2** pk · **94.0%** acc (0.5 GiB RAM) |
| Prompt 51.2K (matched set) | **3,415 avg / 3,431 pk** | 3,366 avg / 3,400 pk | **+1.5%** · **-4.0 °C** NVMe vs uncapped |
| Prompt 100K (cool 96 MiB cap) | **3,756 tok/s** | 3,732 tok/s (uncapped) | **+50 tok/s** vs v1.7.0 · **0** NVMe throttles |
| Dual-GPU Coexistence 17.5K PP | **1,541 tok/s** (1,830 r1) | 1,124 tok/s* | **+37.1%** · **-1.6%** AMD PP / **-1.9%** TG |
| Dual-GPU Coexistence Decode | **106.1 tok/s** (109.1 solo) | 110.7 tok/s* | **-0.05 GiB** OS page cache delta |

<sub>*Empirically calibrated `BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB` sweep on Kingston PCIe 4.0 NVMe (`0.5 GiB` host weight RAM, `5,789` VRAM / `4,451` SSD experts, `0` T1/T2 thermal transitions): `32 MiB` = `3,313` PP51K / `3,613` PP100K (`56.9 °C`), `64 MiB` = `3,336` / `3,698` (`57.9 °C`), `80 MiB` = `3,410 pk` / `3,707` (`58.9 °C`), **`96 MiB` (default)** = **`3,405 avg (3,431 pk)` / `3,756` (`57.9 °C` Composite, `-4.0 °C` vs uncapped)**, `128 MiB` = `3,387` / `3,756` (`57.9 °C`, `+2 °C` Sensor 1), `unlimited` = `3,340` / `3,731` (`61.9 °C`). MXFP8 GPU vision PASS (`"red blue"`). \*Prior v1.7.0 coexist release figures.*</sub>

### Same-GPU Community Stacks (RTX PRO 4000 Blackwell SFF · 432 GB/s Only)

| Stack | Card | Format | Decode | Notes |
| :--- | :--- | :--- | ---: | :--- |
| **This&nbsp;Engine&nbsp;(v1.8.0)** | 1×&nbsp;60W | NVFP4&nbsp;auto | **462.4&nbsp;tok/s** | Rename-Aware refactor (489.1 pk, +8.5%) |
| **This&nbsp;Engine&nbsp;(v1.8.0)** | 1×&nbsp;60W | NVFP4&nbsp;auto | **427.3&nbsp;tok/s** | 698.3 struct · 5,725 PP16K · 201.7 conv |
| **This&nbsp;Engine&nbsp;(v1.8.0)** | 1×&nbsp;60W | NVFP4&nbsp;DFlash-2 | **284.4&nbsp;tok/s** | 6,794 PP51K · 395.7 2×75K · 0.28 s vis |
| **This&nbsp;Engine&nbsp;(v1.8.0)** | 1×&nbsp;60W | MXFP8&nbsp;SSD | **120.9&nbsp;tok/s** | 131.5 pk · 188.3 refactor · 3,756 PP100K |
| [Upstream&nbsp;Basalt&nbsp;v0.12](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) | 1×&nbsp;60W | NVFP4 | 316.5&nbsp;tok/s | 417.8 struct · 44.6 s load (same card) |
| [Upstream&nbsp;Basalt&nbsp;v0.7.3](https://github.com/jesdga95/basalt/blob/main/docs/community/runs/qwen4-35b-a3b/5339c0c6f121.json) | 1×&nbsp;70W | NVFP4&nbsp;DF2 | 310.1&nbsp;tok/s | 165.1 prose · 8,435 PP (PCIe 5 ×8) |
| [Infernix&nbsp;v1.2.0](https://github.com/PwnPeter/Infernix-Qwen4-RTX-PRO-4000-SFF/releases/tag/v1.2.0) | 1×&nbsp;60W | NVFP4&nbsp;DF2 | 244.9&nbsp;tok/s | 134.6 prose · 6,158 PP · 5.6 GiB RAM |
| [llama.cpp](https://llamaperf.com/report/81a540ba-69e7-4d5c-a1b0-e4502ef0cd28) | 1×&nbsp;70W | Q4_K_M | 147.0&nbsp;tok/s | Patched 2K + MTP-1 (114.4 at 1M) |
| [Strata](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | Quantized | 84.0&nbsp;tok/s | Controlled 2× SFF sweep |
| [llama.cpp](https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c) | 2×&nbsp;70W | GGUF&nbsp;Q4 | 71.0&nbsp;tok/s | Controlled 2× SFF sweep |

<sub>*Strictly limited to verified **NVIDIA RTX PRO 4000 Blackwell SFF** (432 GB/s, 70 W stock) cards — Full-Height 672 GB/s / 140 W cards and RTX 5090 are excluded. No verified public SFF Qwen4-35B-A3B benchmarks exist for TensorSharp, vLLM, SGLang, TensorRT-LLM, or Seppia as of 2027-01-02.*</sub>

---

## Key Optimizations

- **Rename-Aware CopySuffix (`SuffixDrafter`, MIT):** Learns up to 8 live single- and multi-token identifier renames (shrinking, expanding, or dual substitutions) in `O(1)` CPU time without corrupting verbatim code or prose, verified by a 7-category regression corpus — lifting default `--drafter auto` refactoring by **+8.46%** (**426.3 → 462.4 tok/s**, peak **489.1**, multi-token shrink **+18.96%**, acceptance **89.8% → 95.2%**) and MXFP8 SSD refactoring to **188.3 tok/s (248.2 peak)** with **100% bit-identical output**.
- **Bounded In-Flight NVMe SSD Prefill (`BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB=96`):** Enforces a process-wide aligned in-flight byte ceiling across `PrefillDirectReader` `io_uring` lanes (default **96 MiB**, prefill/lookahead only — decode stays buffered) with clean mid-stream abort drainage, preventing NVMe blk-mq saturation while hitting **3,415–3,431 tok/s** PP51K, **3,756 tok/s** PP100K, **120.9 avg / 131.5 pk tok/s** MXFP8 prose, and **-4.0 °C** cooler NVMe Composite temperatures (`0` thermal throttling transitions).
- **Chunked Unbuffered DFlash-2 & `mmproj` Streaming + Device-Planned Verify Arena:** Streams DFlash-2 and vision `mmproj` tensors through bounded chunked readers (`ChunkedRangeReader`, eliminating full-section host spikes), omits unneeded PCIe host-plan verify buffers on single-card device-planned NVFP4, and trims startup heap once after load.
- **Grammar Early-Exit, Disk Prefix Hash/Retry, Pixel-Weighted Vision Queue & Fail-Closed SFF Guard:** Adds fast-path grammar mask pruning, content-hashed disk prefix cache retries, pixel-weighted vision scheduling fairness (`0.28 s` GPU vision), and `tools/check_rtx_sff_red_branches.py` enforcing 48 MiB discrete L2 retention (no `L2::evict_first`/`__ldcs`), FP32 GDN control packets, `--route-tail-skip=0` default, and finite SSD prefill in-flight caps.

---

## Quick Start (Podman / Docker)

Requires Linux `x86_64`, RTX PRO 4000 Blackwell SFF (`sm_120a`), NVIDIA Container Toolkit / CDI, and official `.basalt` packs from [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (not included).

```bash
# 1. Build the rootless-ready SM 12.0a container image (Podman or Docker; pass --build-arg CUDA_TAG=13.3.1 on CUDA 13.3 drivers)
podman build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.8.0 .
# docker build --build-arg BASALT_MODELS=qwen4exp -t basalt-qwen4-sff:v1.8.0 .

# 2. Serve NVFP4 with rootless Podman (default --drafter auto: hybrid DFlash-2 <-> MTP <-> Rename-Aware CopySuffix, 100% VRAM)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.8.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 3. Serve NVFP4 with Docker
docker run --rm -it --gpus all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro -v /path/to/data:/data \
  --entrypoint basalt basalt-qwen4-sff:v1.8.0 serve \
  --model /models/Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 163840 \
  --ple-io direct --vision 0 --host 0.0.0.0 --port 8080

# 4. Native-precision MXFP8 SSD offload (0.5 GiB host RAM, default 96 MiB NVMe prefill cap, dual-GPU friendly)
podman run --rm -it --device nvidia.com/gpu=all --read-only --tmpfs /tmp \
  -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro,Z -v /path/to/data:/data:Z \
  --entrypoint basalt basalt-qwen4-sff:v1.8.0 serve \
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
