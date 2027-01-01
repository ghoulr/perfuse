# 构建与开发

在 Linux x86_64 上从仓库根目录运行以下命令。安装 [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28)，将 `blood` 加入 PATH。先按 [CI](../.github/workflows/ci.yml) 检查控制面，无需 GPU 或模型权重。

```sh
blood pkg fetch
blood --frozen check
blood --frozen lint
blood --frozen test
```

## 构建服务

选择一种后端。切换工具链或 GPU 架构时使用干净的构建目录。开发版动态加载原生库，运行时保留下面的 `LD_LIBRARY_PATH`。

### NVIDIA

安装 CMake 3.20+、支持 CUDA 的 Clang、CUDA Toolkit 和 cuBLASLt。将 `CUDA_ROOT` 指向工具包目录。JPEG 需要 nvJPEG，PNG 和 WebP 分别需要 libpng 和 libwebp。默认目标为 Ada，Blackwell 用 `sm_120`。正式包的工具链组合见[发布脚本](../scripts/build-release.sh)。

```sh
cmake -S pkg/backend_cuda/csrc -B pkg/backend_cuda/csrc/build \
  -DCUDA_ARCH=sm_89 -DCUDA_ROOT="${CUDA_ROOT:?Set CUDA_ROOT}" \
  -DNVJPEG_ROOT="${NVJPEG_ROOT:-$CUDA_ROOT}"
```

### AMD

安装 ROCm、hipcc、HIP 和 hipBLASLt。图像输入需要 libjpeg 开发包，可选 libpng 和 libwebp。

```sh
cmake -S pkg/backend_cuda/csrc -B pkg/backend_cuda/csrc/build \
  -DPERFUSE_ROCM=ON -DROCM_ARCH=gfx1151 -DCMAKE_PREFIX_PATH=/opt/rocm
```

### 链接与运行

```sh
cmake --build pkg/backend_cuda/csrc/build
mkdir -p build
blood --frozen build server.main --release -o build/perfuse
export LD_LIBRARY_PATH="$PWD/pkg/backend_cuda/csrc/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$PWD/build:$PATH"
perfuse --help
```

回到[快速开始](../README.md#启动聊天服务)启动服务。出现 `libperfuse_cuda_ops.so` 加载错误时，在启动服务的终端重新设置上述库路径。

## 设计边界

Blood 管理请求、调度和模型生命周期。GPU 后端按设备和权重选择计算方式。两侧通过 C ABI 传递句柄、缓冲区和状态码，避免让调用方依赖 C++ 对象布局或异常机制。

- [模型能力](../pkg/core/README.md) 决定执行路径。不同架构可以使用不同的缓存和调度策略。
- [HTTP 与模型协议](../pkg/api/README.md) 分开演进，让新模型能复用现有客户端。
- [架构契约](../pkg/engine/src/architecture_contract_tests.blood) 在 CPU 上验证行为边界。设备数值、显存和吞吐需要[独立实测](../benchmarks/README.md)。

## 发布

PR 运行 [CI](../.github/workflows/ci.yml)。完整 GPU 构建成本较高，仅新建正式版本标签 `vX.Y.Z` 时触发[发布工作流](../.github/workflows/release.yml)。各架构独立打包，用户只需下载目标平台的产物。
