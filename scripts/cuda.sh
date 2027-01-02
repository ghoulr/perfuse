#!/usr/bin/env bash
# Assemble a shared Clang toolkit from NVIDIA's Linux x86_64 redist manifest.
set -euo pipefail
lock=$(dirname "$0")/cuda.lock
read -r version < "$lock"
root=${XDG_CACHE_HOME:-$HOME/.cache}/perfuse/cuda
mkdir -p "$root"
root=$(realpath "$root")
target=$root/$version
if [[ -d $target ]]; then
    cmp "$lock" "$target/cuda.lock"
    echo "$target"
    exit
fi
work=$(mktemp -d "$root/.download.XXXXXXXX")
trap '(cd "$root" && rm -rf -- "${work##*/}")' EXIT
mkdir "$work/toolkit"
url=https://developer.download.nvidia.com/compute/cuda/redist
while read -r name rev sha lib; do
    file=$name-linux-x86_64-$rev-archive
    echo "Downloading $file" >&2
    curl -fsSL --retry 3 --proto '=https' "$url/$name/linux-x86_64/$file.tar.xz" -o "$work/pkg"
    echo "$sha  $work/pkg" | sha256sum -c - >&2
    case $name in
        cuda_nvcc) files=(bin include) ;;
        libnvvm) files=(nvvm/libdevice) ;;
        *) files=(include) ;;
    esac
    if [[ $lib != - ]]; then files+=("lib/${lib%.*}*"); fi
    tar -xJf "$work/pkg" -C "$work/toolkit" --strip-components=1 --wildcards "${files[@]/#/$file/}"
done < <(tail -n +2 "$lock")
cp "$lock" "$work/toolkit/"
# Concurrent worktrees may finish the same download first.
mv -Tn "$work/toolkit" "$target"
cmp "$lock" "$target/cuda.lock"
echo "$target"
