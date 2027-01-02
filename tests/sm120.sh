#!/usr/bin/env bash
# Build on the development host and run native CUDA tests on a Blackwell GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:?Usage: tests/sm120.sh SSH_HOST}
tests=(fitq speculative qwen4_kv dflash2 concurrent prefix state_cache logit_mask moe_cache moe_prefetch grouped_prefill pooling q5_k)
cuda=$(bash scripts/cuda.sh)
out="$PWD/build/sm120"
native=pkg/backend_cuda/csrc/build
mkdir -p "$native" "$out"/{home,bin} "$out/src/$native"

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/work \
    -v "$cuda:/opt/cuda:ro" -v "$out/home:/work" -v "$out/bin:/out" -w /src \
    -v "$PWD/workspace.blood:/src/workspace.blood:ro" -v "$PWD/package.lock:/src/package.lock:ro" \
    -v "$PWD/app:/src/app:ro" -v "$PWD/pkg:/src/pkg:ro" -v "$PWD/tests:/src/tests:ro" \
    -v "$out/src/$native:/src/$native" \
    perfuse-sm120:verified bash -ec '
    blood pkg fetch
    p=pkg/backend_cuda/csrc
    cmake -S "$p" -B "$p/build" -U "PERFUSE_CU*_LIB" -U "NVJPEG_*" -DCUDA_ROOT=/opt/cuda -DCUDA_ARCH=sm_120
    cmake --build "$p/build"
    blood check
    blood lint
    blood test
    blood build server.main -o /out/perfuse --release
    cmake --build "$p/build" --target "${@/#/check_}"
    cp "$p/build/libperfuse_cuda_ops.so" "${@/#/$p/build/test_cuda_}" /out/
    cd /out
    for elf in perfuse libperfuse_cuda_ops.so "${@/#/test_cuda_}"; do
        patchelf --set-rpath "\$ORIGIN" "$elf"
    done
' bash "${tests[@]}"

rsync -azL --mkpath "$cuda/lib/"*.so.13 "$host:perfuse-sm120/bin/"
rsync -az --mkpath "$out/bin"/{perfuse,libperfuse_cuda_ops.so} "${tests[@]/#/$out/bin/test_cuda_}" "$host:perfuse-sm120/bin/"
ssh "$host" bash -se -- "${tests[@]}" <<'REMOTE'
cd "$HOME/perfuse-sm120"
unset LD_LIBRARY_PATH
export CUDA_DISABLE_PTX_JIT=1
export DFLASH2_MODEL="$PWD/draft"
for test in "$@"; do
    echo "Running $test"
    "bin/test_cuda_$test"
done
REMOTE
