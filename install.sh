#!/usr/bin/env bash
set -euo pipefail

die() { echo "perfuse: $*" >&2; exit 1; }

detect_arch() {
    if command -v nvidia-smi >/dev/null; then
        case $(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u) in
            8.9) echo sm89; return ;;
            12.0) echo sm120; return ;;
        esac
    fi
    if grep -qs '^gfx_target_version 110501$' /sys/class/kfd/kfd/topology/nodes/*/properties; then
        echo gfx1151
        return
    fi
    die "Cannot select a GPU. Specify --arch sm89, sm120 or gfx1151."
}

download() {
    curl -fsSL --retry 3 --proto '=https' "$url/$1" -o "$tmp/$1"
}

install_release() {
    [[ $(uname -sm) == 'Linux x86_64' ]] || die "Releases require Linux x86_64"
    arch=${arch:-$(detect_arch)}
    case $arch in sm89|sm120|gfx1151) ;; *) die "Unsupported architecture: $arch" ;; esac
    local url=https://github.com/ghoulr/perfuse/releases
    if [[ $version == latest ]]; then
        url+=/latest/download
    else
        [[ $version =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "Expected a version like v0.6.0"
        url+=/download/$version
    fi
    download SHA256SUMS
    local archive
    archive=$(awk -v arch="$arch" '$2 ~ ("^perfuse-[0-9]+[.][0-9]+[.][0-9]+-linux-x86_64-" arch "[.]tar[.]zst$") {print $2}' "$tmp/SHA256SUMS")
    [[ -n $archive && $archive != *$'\n'* ]] || die "Expected one archive for $arch"
    echo "Downloading $archive"
    download "$archive"
    (cd "$tmp" && sha256sum --check --ignore-missing SHA256SUMS)
    tar --zstd -xf "$tmp/$archive" -C "$stage" --strip-components=1
}

install_local() {
    local backend=libperfuse_cuda_ops.so
    install -m755 build/perfuse "$native/$backend" "$stage/"
    install -m644 LICENSE "$stage/"
    mkdir "$stage/licenses"
    install -m644 pkg/backend_cuda/csrc/LICENSE.exllamav3 pkg/grammar/JSON-SCHEMA-LICENSE.txt "$stage/licenses/"
    patchelf --set-rpath "\$ORIGIN" "$stage/perfuse"
    patchelf --set-rpath "\$ORIGIN/runtime/lib" "$stage/$backend"
    if patchelf --print-needed "$stage/$backend" | grep '^libcudart[.]' >/dev/null; then
        cp scripts/cuda.lock "$stage/"
    else
        arch=gfx1151
    fi
}

fetch_package() {
    echo "Downloading ${1##*/}"
    curl -fsSL --retry 3 --proto '=https' "$1" -o "$tmp/pkg"
    echo "$2  $tmp/pkg" | sha256sum -c -
}

# Inspect the same library search path that a clean login will use.
resolve_lib() {
    awk -v lib="$1" '$1 == lib && $3 ~ /^\// {sub(/^.*=> /,""); sub(/ \(0x.*$/,""); print; exit}' "$tmp/deps"
}

# NVIDIA components have independent versions. Require the same ABI major.
compatible_cuda() {
    local file
    file=$(realpath "$1")
    [[ ${file##*/} == "$2."* ]] && printf '%s\n' "$3" "${file##*.so.}" | sort -VC
}

install_cuda() {
    local version name rev sha lib path file
    local url=https://developer.download.nvidia.com/compute/cuda/redist
    read -r version < "$stage/cuda.lock"
    local cache=${XDG_CACHE_HOME:-$HOME/.cache}/perfuse/cuda/$version
    while read -r name rev sha lib; do
        [[ $lib != - ]] || continue
        path=$(resolve_lib "$lib")
        if [[ -n $path ]] && compatible_cuda "$path" "$lib" "$rev"; then
            continue
        fi
        mkdir -p "$runtime/lib"
        file=${lib%.*}.$rev
        if [[ -f $dest/runtime/lib/$file ]]; then
            cp -p "$dest/runtime/lib/$file" "$runtime/lib/"
        elif [[ -f $cache/lib/$file ]]; then
            cp -p "$cache/lib/$file" "$runtime/lib/"
        else
            fetch_package "$url/$name/linux-x86_64/$name-linux-x86_64-$rev-archive.tar.xz" "$sha"
            tar -xJf "$tmp/pkg" -C "$runtime" --strip-components=1 --wildcards "*/lib/$file"
        fi
        ln -s "$file" "$runtime/lib/$lib"
    done < <(tail -n +2 "$stage/cuda.lock")
}

has_gfx1151() {
    local dir=$1/hipblaslt/library
    [[ -s $dir/TensileLibrary_lazy_gfx1151.dat && -s $dir/Kernels.so-000-gfx1151.hsaco ]]
}

install_rocm() {
    local lt hip file sha format
    lt=$(resolve_lib libhipblaslt.so.1)
    hip=$(resolve_lib libamdhip64.so.7)
    if [[ -n $lt && -n $hip && $(realpath "$hip") == */libamdhip64.so.7.[1-9]* ]] &&
        has_gfx1151 "${lt%/*}" &&
        env -u LD_LIBRARY_PATH LD_BIND_NOW=1 "$stage/perfuse" --help >/dev/null 2>&1; then
        return
    fi
    # Older releases predate the private runtime search path.
    if [[ ! -f $stage/libperfuse_cuda_ops.so ]] && ! readelf -d "$stage/perfuse" | grep -F "\$ORIGIN/runtime/lib" >/dev/null; then
        command -v patchelf >/dev/null || die "Install patchelf for legacy ROCm releases"
        patchelf --set-rpath "\$ORIGIN/runtime/lib" "$stage/perfuse"
    fi
    if [[ -f $dest/runtime/.rocm-7.1.0 ]] && has_gfx1151 "$dest/runtime/lib"; then
        cp -a "$dest/runtime" "$runtime"
        return
    fi
    command -v ar >/dev/null || die "Install binutils to extract AMD packages"
    mkdir -p "$runtime"
    while read -r file sha; do
        fetch_package "https://repo.radeon.com/rocm/apt/7.1/pool/main/$file" "$sha"
        local -a files=('./opt/rocm-7.1.0/lib/lib*.so*')
        format=gz
        if [[ $file == h/hipblaslt/* ]]; then
            format=xz
            files+=('./opt/rocm-7.1.0/lib/hipblaslt/library/*gfx1151*'
                    './opt/rocm-7.1.0/lib/hipblaslt/library/TensileLiteLibrary_lazy_Mapping.dat'
                    './opt/rocm-7.1.0/lib/hipblaslt/library/hipblaslt*')
        fi
        ar p "$tmp/pkg" "data.tar.$format" | tar -x -C "$runtime" --strip-components=3 \
            --use-compress-program="${format/gz/gzip}" --wildcards "${files[@]}"
    done <<'PACKAGES'
c/comgr/comgr_3.0.0.70100-20~22.04_amd64.deb 65e7c64e61585838ca55a33a8b7c8b6fa36f0a7b57bac8a4c2b9a3ab484d2b48
h/hip-runtime-amd/hip-runtime-amd_7.1.25424.70100-20~22.04_amd64.deb e21a53a2537413baf03b2936a016c5b0701e12f8bc42872346b52252cb8bbd30
h/hipblaslt/hipblaslt_1.1.0.70100-20~22.04_amd64.deb 0f5e753be845eb09eea483d0004a9fb4e7d916fbca35b2999625e26253e72147
h/hsa-rocr/hsa-rocr_1.18.0.70100-20~22.04_amd64.deb 189a9bb319fcbcda6178af7064a860fcf8e0ea029b94d31d290eaf6c36ea8f97
r/rocprofiler-register/rocprofiler-register_0.6.0.70100-20~22.04_amd64.deb 522b2231c43a3b6533d62243d68b345738078beedff7906f50a0b15d0120560b
r/roctracer/roctracer_4.1.70100.70100-20~22.04_amd64.deb 90b9a31fed0d2803a8ba6afd1409ae059e6fbe56d028ebcd72f2d5902f1f770c
PACKAGES
    has_gfx1151 "$runtime/lib" || die "Missing gfx1151 kernel data"
    touch "$runtime/.rocm-7.1.0"
}

prefix=$HOME/.local
version=latest
arch=
native=
while (( $# )); do
    case $1 in
        --prefix) prefix=${2:?Missing prefix} ;;
        --version) version=${2:?Missing version} ;;
        --arch) arch=${2:?Missing architecture} ;;
        --local) native=${2:?Missing backend directory} ;;
        -h|--help) echo "Usage: install.sh [--prefix DIR] [--version vX.Y.Z] [--arch sm89|sm120|gfx1151]"; exit ;;
        *) die "Unknown option: $1" ;;
    esac
    shift 2
done

dest=$prefix/lib/perfuse
bin=$prefix/bin/perfuse
[[ ! -d $bin ]] || die "Expected a file: $bin"
[[ ! -e $dest || -f $dest/.installed ]] || die "Unmanaged directory: $dest"
mkdir -p "$prefix/bin" "$prefix/lib"
tmp=$(mktemp -d "$prefix/lib/.perfuse.XXXXXXXX")
cleanup() {
    if [[ ! -e $dest && -d $tmp/old ]]; then
        mv -T "$tmp/old" "$dest"
    fi
    (cd "$prefix/lib" && rm -rf -- "${tmp##*/}")
}
trap cleanup EXIT
stage=$tmp/new
mkdir "$stage"
if [[ -n $native ]]; then
    install_local
else
    install_release
fi
runtime=$stage/runtime
env -u LD_LIBRARY_PATH ldd "$stage/perfuse" > "$tmp/deps"
if [[ -f $stage/cuda.lock ]]; then
    install_cuda
elif [[ $arch == gfx1151 ]]; then
    install_rocm
fi
env -u LD_LIBRARY_PATH LD_BIND_NOW=1 "$stage/perfuse" --help >/dev/null
touch "$stage/.installed"
ln -s ../lib/perfuse/perfuse "$tmp/link"
if [[ -e $dest ]]; then
    mv -T "$dest" "$tmp/old"
fi
mv -T "$stage" "$dest"
if ! mv -Tf "$tmp/link" "$bin"; then
    mv -T "$dest" "$stage"
    exit 1
fi
echo "Installed $bin"
