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

apt-get update -o Acquire::Retries=3
install_packages ca-certificates curl git
mkdir -p /etc/apt/keyrings
case "$arch" in
    sm89|sm120)
        llvm=23
        cuda=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64
        add_repo cuda "$cuda/3bf863cc.pub" \
            7eb71103e32e813ea3e1c06bdb01b143f36feb8d83ecac2b0c11c9273f9e6822 "$cuda/ /"
        packages=(libcurand-dev-12-8 cuda-nvcc-12-8 cuda-nvprune-12-8 libcublas-dev-12-8 libnvjpeg-dev-12-8)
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
install_packages "clang-$llvm" "lld-$llvm" build-essential cmake zstd libpng-dev libwebp-dev zlib1g-dev "${packages[@]}"

if [[ $arch == sm* ]]; then
    # Keep the qualified CUDA 12.8 libraries and use the 13.2 assembler for Clang 23.
    curl -fsSL --retry 3 "$cuda/cuda-nvcc-13-2_13.2.51-1_amd64.deb" -o nvcc.deb
    echo '1ec2156734233034db996310e49168d9922f83ed469b4c560e62ba3f70153323  nvcc.deb' | sha256sum -c -
    dpkg-deb -x nvcc.deb nvcc
    install nvcc/usr/local/cuda-13.2/bin/ptxas /usr/local/cuda-12.8/bin/
else
    echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf
    ldconfig
fi

curl -fsSL --retry 3 https://github.com/anomalyco/blood/releases/download/v0.0.28/blood-0.0.28-linux-x86_64.tar.gz -o blood.tar.gz
echo '6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b  blood.tar.gz' | sha256sum -c -
mkdir -p /opt/blood
tar -xzf blood.tar.gz -C /opt/blood
