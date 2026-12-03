# Scream-GFX900

**Scream's MoE engine on AMD Radeon Instinct MI25 (gfx900 / Vega 10).**
A HIP port of [Scream-P100](https://github.com/Megla123/Scream-P100)'s two-card split engine, running
Qwen3.8 Flash-Next 177B on two 2017 server cards in an office PC.

![Scream on 2x MI25: 26.5 tok/s writing, 369 tok/s prefill](hip-gfx900/mi25-scream-results.png)

| Flash-Next 177B IQ3_S, 4k context | 2x MI25 (this fork) | 2x P100 (upstream Scream) | llama.cpp ROCm, same MI25s |
|---|---|---|---|
| Writing | **26-27 tok/s** | 32.0 tok/s | 5.0 tok/s |
| Prefill, 3,105-token prompt | **~368 tok/s** (8.4-8.5 s) | ~398 tok/s (7.8 s) | |

Correctness: the temp-0 answer matches the P100 engine's, and a needle test over a 3,100-token prompt passes.

> **Status: experimental.** Tested on one machine (below). Upstream P100/CUDA builds are unchanged: every
> behaviour change is under `FNX_HIP`. Upstream's own README, with the model downloads and the full switch list,
> is [here](https://github.com/Megla123/Scream-P100#readme).

---

## Contents

- [Test machine](#test-machine)
- [Quick start (Docker)](#quick-start-docker)
- [Settings that matter](#settings-that-matter)
- [What the port changes](#what-the-port-changes)
- [Known issues](#known-issues)
- [Bonus: llama.cpp on MI25](#bonus-llamacpp-on-mi25)
- [Credits](#credits)

## Test machine

| | |
|---|---|
| GPUs | 2x Radeon Instinct MI25 16 GB HBM2, 120 W cap each |
| Links | PCIe 3.0 x4 each over OCuLink: one on a CPU slot, one behind the chipset (NVMe-to-OCuLink adapter) |
| Host | Lenovo office desktop, i5-8600T (6 cores), 64 GB RAM |
| Software | Proxmox (kernel 7.0-pve), engine in Docker inside an unprivileged LXC, ROCm 7.2.4 |
| Model | Qwen3.8 Flash-Next 177B, GSQ-RCO IQ3_S (as upstream), MTP drafts |

## Quick start (Docker)

### 1. Host

- **BIOS:** Above 4G Decoding on (each MI25 needs its 16 GiB BAR). If a card sits at PCIe Gen1, check the BIOS link-speed setting.
- **External GPU power:** switch the cards' power supply on **before** the host boots, or a card will not show up.
- **Kernel command line** (this alone took RAM-to-card copies from 1.25 to 3.4 GB/s):
  ```
  intel_iommu=on iommu=pt pcie_aspm=off
  ```
  With GRUB: add them to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `update-grub`, reboot,
  and check `cat /proc/cmdline`.
- **Power cap** (optional; 120 W kept both cards near 82 °C junction in a small case):
  ```
  for h in /sys/class/drm/card*/device/hwmon/hwmon*; do
    grep -q 0x1002 $h/../vendor 2>/dev/null && echo 120000000 > $h/power1_cap; done
  ```

### 2. Proxmox LXC (skip on bare metal)

Pass the render nodes and `/dev/kfd` to the container, and allow nesting for Docker:

```
pct set <CTID> -features nesting=1,keyctl=1 \
  -dev0 /dev/dri/renderD129,mode=0666 -dev1 /dev/dri/renderD130,mode=0666 -dev2 /dev/kfd,mode=0666
```

Check your render node numbers with `ls -l /dev/dri/by-path/`. Give the LXC enough RAM: the engine holds about
44 GB with the settings below.

### 3. Build the image

```
git clone -b gfx900 https://github.com/bicktwister/Scream-GFX900.git
cd Scream-GFX900
docker build -t scream-gfx900 -f hip-gfx900/Dockerfile hip-gfx900
```

The [Dockerfile](hip-gfx900/Dockerfile) starts from AMD's `rocm/dev-ubuntu-22.04:7.2.4-complete` and copies in the
gfx900 rocBLAS kernels from the 6.3.4 image, because ROCm 7 no longer ships them. Both images are large: point
Docker's `data-root` at a big disk first (`/etc/docker/daemon.json`).

### 4. Start the container

```
docker run -it --name scream-mi25 \
  --device /dev/kfd --device /dev/dri --group-add video \
  --ipc=host --ulimit core=0 \
  -v $PWD:/work -v /path/to/models:/models \
  scream-gfx900 bash
```

`--ulimit core=0` matters: if the engine crashes it otherwise writes a core file the size of its memory (about 40 GB).
Check both cards: `rocminfo | grep -E 'Name: *gfx'` should list `gfx900` twice.

To get back in later: `docker start scream-mi25 && docker exec -it scream-mi25 bash`.

### 5. Build the engine

You need [Strata](https://github.com/Niko1221/Strata) 0.2.9 next to it: its HIP headers are part of the build,
and its server runs the engine.

```
cd /work
git clone https://github.com/Niko1221/Strata.git /work/strata    # then check out the 0.2.9 release
STRATA=/work/strata bash hip-gfx900/build-gfx900.sh
```

This builds `build-gfx900/strata-split-2` with `hipcc -O3 --offload-arch=gfx900` (a few minutes on 6 cores).
Set up Strata's server once with its own `setup.sh`.

### 6. Model files

Exactly as upstream: the Flash-Next IQ3_S GGUF, the MTP runtime (`mtp-rt`) and the tokenizer, prepared by
Scream's own scripts. Follow [upstream's README](https://github.com/Megla123/Scream-P100#readme) for these.

### 7. Profile and run

Start from [`hip-gfx900/profile-mi25-example.json`](hip-gfx900/profile-mi25-example.json): set `exe`, `cwd`, the
model paths, and your own `api_key`. Then:

```
ulimit -c 0
bash run.sh /path/to/scream-data --config /path/to/profile-mi25.json \
  --host 0.0.0.0 --port 8098 --strata /work/strata
```

Loading takes about 2.5-4 minutes, mostly reading the model from disk. The engine prints a gfx900 notice and its
self-test result at start, and `sfnx: loaded ...` when it is ready.

## Settings that matter

For two 16 GB cards and 64 GB of RAM (all in the example profile):

| Switch | Value | Why |
|---|---|---|
| `FNX_STAGE_COPY` | `batch 6` | **The big one** (default on HIP). The prompt path copies each layer's experts with one 6-block GPU kernel instead of the copy engine. Prefill 37 s -> 8.4 s. |
| `FNX_PF_STAGE_MIB` / `FNX_PF_TAIL_MIB` | 384 / 1500 | A bigger expert stage, held in VRAM slots lent only while reading a prompt. |
| `FNX_EXPERT_RAM_GIB` / `FNX_EXPERT_DYN_GIB` | 29 / 9 | How the 177B's experts split between RAM and VRAM on 2x 16 GB. |
| `FNX_PF_ROWS` | 4096 | Read a whole prompt as one chunk. |
| `FNX_CLOCK_K` | 3 | The expert cache keeps busy experts in VRAM. |
| `FNX_PREFETCH_WANT` / `FNX_PREFETCH_MIN_T` | 2 / 2 | Fewer, better expert guesses on slow x4 links. |
| `FNX_MTP_NORM_STREAMS` | 1 | Better draft acceptance (81 -> 86 %). |
| `FNX_QSA_STAGE` | 1 | Faster attention selection for small windows. |
| `FNX_PF_DMA`, `FNX_P100_DMA`, `FNX_PEER` | 0 | See known issues. |

**Live tuning:** set `FNX_STAGE_COPY_FILE=/some/file` and the engine re-reads that file's first line every 2 s
(`batch 6`, `batch 8`, `kernel 32`, `sdma`, ...), so you can try stage-copy settings between prompts without a restart.

## What the port changes

- **wave64:** Vega runs 64-lane waves; Scream's kernels assume 32-lane warps. Strata's HIP shim already uses 32-wide
  shuffles; `ballot_sync` and `match_any` were the two that let each half see the other's lanes (symptom: "ring
  error 2", NaN). Fixed in [`strata-intrinsics-wave64.patch`](hip-gfx900/strata-intrinsics-wave64.patch) and
  [`shim/fnx_gfx900.h`](hip-gfx900/shim/fnx_gfx900.h).
- **P100 code paths:** built with `FNX_ARCH=60`. Like the P100, Vega 10 has no tensor cores and no int8 dot product.
- **PTX-only spots** (under `FNX_HIP`): L2 prefetch skipped, `%globaltimer` -> `wall_clock64()`, `prmt` emulated.
- **gfx900 accepted** by the card check; the tensor-core self-tests are skipped below `FNX_ARCH` 70.
- **Prompt-path expert staging by GPU kernels** (`prefill.cu`, HIP only). On gfx900, a copy-engine copy that waits on
  another stream's event crawls, and the profiler books that wait as `sum`. Copying each layer's experts with one
  small batched kernel took prefill from 37 s to 8.4 s.
- The prompt profiler converts `wall_clock64()` ticks with the device's real clock rate.

The engine diff is about 170 lines in 7 files; everything else is in [`hip-gfx900/`](hip-gfx900/).

## Known issues

- **`FNX_P100_DMA=1`** (copy-engine path for missed experts while writing): warm-up hangs, then
  "window: a ring sum timed out". Left off; writing uses the default in-place path.
- **`GPU_MAX_HW_QUEUES=16`:** HSA out of resources at start.
- **`rocprofv3` kernel tracing** deadlocks the prompt path's ring (two kernels spin-wait on each other).
- **No P2P:** this is the `FNX_HOSTRING` build, so the cards trade sums through page-locked host memory. On this
  machine one card sits behind the chipset anyway; the exchange is about 1.3 s of the 8.4 s prefill.
- **Writing gap to the P100 (~83 %)** is mostly memory bandwidth: 484 GB/s on the MI25 vs 732 GB/s on the P100.

## Bonus: llama.cpp on MI25

Before the Scream port, the same cards ran llama.cpp. If you just want a dense model, this is the easy route:

![How ROCm runs on retired MI25s](hip-gfx900/mi25-rocm-howto.png)

![Qwen3.8 27B on 2x MI25: 10.7 to 25.4 tok/s](hip-gfx900/mi25-llamacpp-27b.png)

![Three models on two MI25s, llama.cpp Vulkan baseline](hip-gfx900/mi25-llamacpp-baseline.png)

Short version: ROCm 6.3.4 (the last release with gfx900 rocBLAS) beats Vulkan by about 20-28 % for writing.
Use `-sm tensor` with MTP drafts for a dense 27B (`GGML_CUDA_ALLREDUCE=internal`), `-sm none` for looped models,
and `--n-cpu-moe` plus `-ts` for big MoEs.

## Credits

- [Scream-P100](https://github.com/Megla123/Scream-P100) (Megla123) and [Strata](https://github.com/Niko1221/Strata)
  (Niko1221 and the Strata contributors), MIT. This fork keeps their license and notices.
- gfx900 port, tuning and benchmarks: Doodlebob ([bicktwister](https://github.com/bicktwister)).
- Ideas borrowed from [anng-phtk/rocm-vega-llama.cpp](https://github.com/anng-phtk/rocm-vega-llama.cpp) and
  [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp).

Questions, results on other Vega cards (MI50/MI60, Radeon VII, Vega 56/64), or fixes for the known issues are
welcome as issues or pull requests.
