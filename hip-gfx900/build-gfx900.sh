#!/bin/bash
# Build Scream's split engine (strata-split-2: Flash-Next on 2 cards) for AMD gfx900 (Radeon Instinct MI25 / Vega 10), ROCm 7.2.x.
# Run inside a ROCm dev container (see README-gfx900.md):  STRATA=/path/to/strata-v0.2.9 bash hip-gfx900/build-gfx900.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); E=$R/engine; H=$R/hip-gfx900; B=${BUILD:-$R/build-gfx900}; JOBS=${JOBS:-6}
STRATA=${STRATA:?set STRATA to a Strata 0.2.9 checkout: its HIP shim headers are used}
PIN=3cf03257f219afbe7334045ff7c6a06ac68c627d   # the llama.cpp commit Scream pins (ggml-cuda headers)
mkdir -p "$B"/obj "$B"/logs "$B"/tu
if [ ! -f "$B/llama-pin/ggml/src/ggml-cuda/vecdotq.cuh" ]; then
  rm -rf "$B/llama-pin"; mkdir "$B/llama-pin"
  (cd "$B/llama-pin" && git init -q && git remote add origin https://github.com/ggml-org/llama.cpp && git fetch -q --depth 1 origin $PIN && git checkout -q FETCH_HEAD)
fi
G=$B/llama-pin/ggml
rm -rf "$B/strata-inc"; mkdir -p "$B/strata-inc"; cp -r "$STRATA/include" "$B/strata-inc/"
patch -s -p1 -d "$B/strata-inc" < "$H/strata-intrinsics-wave64.patch"     # wave64: ballot_sync gives each 32-lane half its own bits
for p in 0 1 2 3 4 5 6 7 8; do printf '#define FNX_KPART %s\n#include "%s/src/kernels.cu"\n' $p "$E" > "$B/tu/kernels_p$p.cu"; done
export FLAGS="-x hip --offload-arch=gfx900 -std=c++17 -O3 -c -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$H/shim -I$E/src/hip -I$E/src -I$E/tools -I$G/src/ggml-cuda -I$G/src -I$G/include -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -DFNX_DIR=\"$E\" -include $E/p100_compat.h -include $E/src/hip/fnx_hip.h -include $H/shim/fnx_gfx900.h -Wno-unused-result"
export B
echo $E/src/{moe_mma,p100_moe,engine,engine_common,prefill,selftest}.cu $B/tu/*.cu $E/src/{gguf,model,store,elastic,session,batch}.cpp $E/tools/sfnx.cpp | tr ' ' '\n' | \
  xargs -P $JOBS -I{} sh -c 'n=$(basename {}); /opt/rocm/bin/hipcc $FLAGS {} -o $B/obj/$n.o > $B/logs/$n.log 2>&1 && echo "  OK   $n" || { echo "  FAIL $n (see $B/logs/$n.log)"; exit 255; }'
/opt/rocm/llvm/bin/clang++ -std=c++17 -O3 -c $E/src/cpu_experts.cpp -o $B/obj/cpu_experts.cpp.o -I$B/strata-inc/include/strata/hip_compat -I$B/strata-inc/include -I$E/src/hip -I$E/src -I$E/tools -I$G/src -I$G/include -I/opt/rocm/include -D__HIP_PLATFORM_AMD__=1 -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 -DFNX_DIR=\"$E\"
/opt/rocm/bin/hipcc --offload-arch=gfx900 $B/obj/*.o -L/opt/rocm/lib -lhipblas -lamdhip64 -lpthread -ldl -o $B/strata-split-2
echo "built: $B/strata-split-2"
