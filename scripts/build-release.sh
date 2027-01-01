#!/usr/bin/env bash
# Build in a clean Ubuntu container prepared by release-deps.sh.
set -euo pipefail
arch=${1:?Expected sm89, sm120 or gfx1151}
tag=${2:?Expected vMAJOR.MINOR.PATCH}
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid version tag: $tag" >&2; exit 2; }
name=perfuse-${tag#v}-linux-x86_64-$arch
dist=$PWD/dist
work=$(mktemp -d)
out=$work/$name
mkdir -p "$dist" "$out/licenses"
cp LICENSE "$out/"
cp /opt/blood/{LICENSE,THIRD-PARTY-NOTICES.md,UNICODE-LICENSE.txt} "$out/licenses/"
cp pkg/backend_cuda/csrc/LICENSE.exllamav3 pkg/grammar/JSON-SCHEMA-LICENSE.txt "$out/licenses/"
tar --exclude=build -cf - workspace.blood package.lock app pkg | tar -xf - -C "$work"
cd "$work"
export PATH=/opt/blood:$PATH
backend=pkg/backend_cuda
lib=$backend/csrc/build
mkdir -p "$lib"
notices=(libpng-dev libwebp-dev zlib1g-dev)
case "$arch" in
    sm89|sm120)
        export BLOOD_CC=/usr/bin/clang-23
        cuda=/usr/local/cuda-12.8
        cmake -S "$backend/csrc" -B native -DCLANGXX_BIN=/usr/bin/clang++-23 \
            -DCUDA_ROOT="$cuda" -DCUDA_ARCH="sm_${arch#sm}"
        # cuBLASLt shares kernels across minor revisions. Blackwell FP8 also uses 120a.
        codes=(80 86 87 89)
        if [[ $arch == sm120 ]]; then codes=(120 120a); fi
        "$cuda/bin/nvprune" "${codes[@]/#/--generate-code=code=sm_}" \
            "$cuda/lib64/libcublasLt_static.a" -o "$lib/libcublasLt_static.a"
        cp -L "$cuda"/lib64/lib{nvjpeg_static,culibos,cudart_static}.a "$lib/"
        libs='"cublasLt_static", "nvjpeg_static", "culibos", "cudart_static"'
        cp -L "$(g++ -print-file-name=libstdc++.a)" "$lib/"
        unwind=gcc_eh
        notices+=(libstdc++-11-dev libcublas-dev-12-8 libnvjpeg-dev-12-8 cuda-cudart-dev-12-8)
        ;;
    gfx1151)
        export PATH=/opt/rocm/bin:/usr/lib/llvm-21/bin:/opt/rocm/llvm/bin:$PATH HIP_CLANG_PATH=/usr/lib/llvm-21/bin BLOOD_CC=/usr/bin/clang-21
        export LIBRARY_PATH=/opt/rocm/lib
        cmake -S "$backend/csrc" -B native -DPERFUSE_ROCM=ON -DROCM_ARCH="$arch" -DCMAKE_PREFIX_PATH=/opt/rocm
        cp -L /usr/lib/x86_64-linux-gnu/libjpeg.a "$lib/"
        cp "$("$BLOOD_CC" --rtlib=compiler-rt -print-libgcc-file-name)" "$lib/libbuiltins.a"
        libs='"hipblaslt", "amdhip64", "jpeg", "builtins"'
        # ROCm already uses the system C++ runtime and unwinder.
        unwind=gcc_s
        notices+=(libjpeg-turbo8-dev libclang-rt-21-dev)
        ;;
    *) echo "Unknown architecture: $arch" >&2; exit 2 ;;
esac
cmake --build native --target perfuse_cuda_archive
if [[ $arch == gfx1151 ]]; then
    # Keep C++ template instantiations private to avoid interposing on ROCm libraries.
    objcopy --wildcard --keep-global-symbol='perfuse_cuda_*' native/libperfuse_cuda_ops.a
fi
cp native/libperfuse_cuda_ops.a /usr/lib/x86_64-linux-gnu/lib{png16,webp,z}.a "$lib/"
# Update only the build copy. Development builds keep the shared backend.
sed -i "s/\[\"perfuse_cuda_ops\"\]/[\"perfuse_cuda_ops\", $libs, \"png16\", \"webp\", \"z\", \"stdc++\", \"$unwind\", \"m\", \"dl\", \"pthread\", \"rt\"]/" "$backend/package.blood"
blood pkg fetch
blood --frozen build server.main --release -o "$out/perfuse"

readelf -d "$out/perfuse" | grep NEEDED
for so in $(readelf -d "$out/perfuse" | awk -F '[][]' '/NEEDED/ {print $2}'); do
    case "$so" in
        libc.so.6|libm.so.6|libgcc_s.so.1|libpthread.so.0|libdl.so.2|librt.so.1|ld-linux-x86-64.so.2) ;;
        libhipblaslt.so.1|libamdhip64.so.7|libstdc++.so.6) [[ $arch == gfx1151 ]] ;;
        *) echo "Unexpected dynamic dependency: $so" >&2; exit 1 ;;
    esac
done
glibc=$(readelf -V "$out/perfuse" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
echo "Highest required glibc symbol version: $glibc"
dpkg --compare-versions "${glibc#GLIBC_}" le 2.35
if [[ $arch == gfx1151 ]]; then
    if nm -DC --defined-only "$out/perfuse" | grep 'std::'; then exit 1; fi
    glibcxx=$(readelf -V "$out/perfuse" | grep -oE 'GLIBCXX_[0-9.]+' | sort -Vu | tail -1)
    dpkg --compare-versions "${glibcxx#GLIBCXX_}" le 3.4.30
fi
env -i "$out/perfuse" --help
env -i "$out/perfuse" bench --help | grep -F "perfuse bench solo"
for package in "${notices[@]}"; do
    cp "/usr/share/doc/$package/copyright" "$out/licenses/$package.txt"
done
tar --zstd -cf "$dist/$name.tar.zst" "$name"
