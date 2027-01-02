#!/usr/bin/env bash
# Run only inside a disposable Ubuntu 22.04 build container.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
arch=${1:?Expected sm89, sm120 or gfx1151}
tmp=$(mktemp -d)
cd "$tmp"
install_packages() {
    apt-get -o Acquire::Retries=3 install -y --no-install-recommends "$@"
}
add_repo() {
    local name=$1 url=$2 sha=$3 source=$4
    curl -fsSL --retry 3 "$url" -o "$name.asc"
    echo "$sha  $name.asc" | sha256sum -c -
    install -m 644 "$name.asc" "/etc/apt/keyrings/$name.asc"
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/$name.asc] $source" > "/etc/apt/sources.list.d/$name.list"
}

install_cuda_sysroot() {
    local root=/opt/sysroot sha path link cc
    # Debian 10 supplies glibc 2.28, startup objects and matching GCC libraries.
    while read -r sha path; do
        curl -fsSL --retry 3 "https://archive.debian.org/debian/pool/main/$path" -o package.deb
        echo "$sha  package.deb" | sha256sum -c -
        dpkg-deb -x package.deb "$root"
    done <<'PACKAGES'
a52d5216858c7185bc245e52ad95a6ad515d087bc25e8556df06c5626b41a837 g/gcc-8/libgcc-8-dev_8.3.0-6_amd64.deb
b1bb7611f3372732889d502cb1d09fe572b5fbb5288a4a8b1ed0363fecc3555a g/gcc-8/libgcc1_8.3.0-6_amd64.deb
79965b74e6c839e7b90d24ac5b61840f57872ecb1e4ac1007937036c85364f82 g/gcc-8/libstdc++-8-dev_8.3.0-6_amd64.deb
0ee0f0bfcd7b59ffda1dbc76ef58fa79512913204f2a336206467bfbf45bc69f g/glibc/libc6_2.28-10+deb10u1_amd64.deb
76b8413920d91a9a4289f99839933d0d30095e0ec12b05bb4f1a7f27e5ef4a55 g/glibc/libc6-dev_2.28-10+deb10u1_amd64.deb
c512f30f5abe413464b79ed23b54958df8cc104446c3ae93d83d28e23728a571 l/linux/linux-libc-dev_4.19.249-2_amd64.deb
1b00f7cef567645a7e695caf6c1ad395577e7d2e903820097ebd3496ddcfcc84 g/gcc-8/gcc-8-base_8.3.0-6_amd64.deb
5cc70625329655ff9382580971d4616db8aa39af958b7c995ee84598f142a4ee g/gcc-8/libstdc++6_8.3.0-6_amd64.deb
PACKAGES
    # Debian's absolute libpthread, libdl and libgcc symlinks otherwise escape the sysroot.
    while read -r link; do
        ln -sfn "$root$(readlink "$link")" "$link"
    done < <(find "$root" -type l -lname '/*')
    # Keep -I/usr/include out of the CUDA compiler's search path.
    cp -a /usr/include/{png*.h,libpng16,webp,zlib.h,zconf.h} "$root/usr/include/"
    for cc in clang clang++; do
        printf '#!/bin/sh\nexec /usr/bin/%s-23 --sysroot=/opt/sysroot "$@"\n' "$cc" > "$root/$cc"
        chmod +x "$root/$cc"
    done
}

apt-get update -o Acquire::Retries=3
install_packages ca-certificates curl git
mkdir -p /etc/apt/keyrings
case "$arch" in
    sm89|sm120)
        llvm=23
        packages=(clang-tools-23 xz-utils)
        ;;
    gfx1151)
        llvm=21
        add_repo rocm https://repo.radeon.com/rocm/rocm.gpg.key \
            2de99e2354646a90d9903e2a669fc4e36b02c1bbff7075c481e12d7edab2c88b \
            "https://repo.radeon.com/rocm/apt/7.1 jammy main"
        printf "Package: *\nPin: origin repo.radeon.com\nPin-Priority: 600\n" > /etc/apt/preferences.d/rocm
        packages=(clang-tools-21 libclang-rt-21-dev hip-dev rocm-device-libs hipblaslt-dev libjpeg-dev)
        ;;
    *) exit 2 ;;
esac
add_repo llvm https://apt.llvm.org/llvm-snapshot.gpg.key \
    8b2a587ffd672c4687e7581dad4b2f6c1bb2ad6b480cd9771ba2ff48e0b8c75d \
    "https://apt.llvm.org/jammy/ llvm-toolchain-jammy-$llvm main"
apt-get update -o Acquire::Retries=3
install_packages "clang-$llvm" "lld-$llvm" build-essential cmake patchelf zstd libpng-dev libwebp-dev zlib1g-dev "${packages[@]}"

if [[ $arch == gfx1151 ]]; then
    echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf
    ldconfig
else
    install_cuda_sysroot
fi

curl -fsSL --retry 3 https://github.com/anomalyco/blood/releases/download/v0.0.28/blood-0.0.28-linux-x86_64.tar.gz -o blood.tar.gz
echo '6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b  blood.tar.gz' | sha256sum -c -
mkdir -p /opt/blood
tar -xzf blood.tar.gz -C /opt/blood
