# 构建与开发

在 Linux x86_64 上从仓库根目录运行以下命令。安装 [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28)，将 `blood` 加入 PATH。先按 [CI](../.github/workflows/ci.yml) 检查控制面，无需 GPU 或模型权重。

```sh
blood pkg fetch
blood --frozen check
blood --frozen lint
blood --frozen test
```

## 构建服务

安装 GNU Make、CMake 3.20+ 和 patchelf。以下命令从仓库根目录运行。第一次构建会执行 `blood pkg fetch`。

### NVIDIA

需要支持 CUDA 13.2 的 Clang、clang-linker-wrapper、curl、GNU tar、xz 和 sha256sum。发布环境使用 Clang 23。避开 Blood 报告过错误编译的 Clang 23.1.5，建议 23.1.8 或更新补丁版。PNG 和 WebP 需要对应开发包。

```sh
make                    # RTX 40 系列，默认 sm89
make ARCH=sm120         # RTX 50 系列
```

构建、发布和 SM120 测试共用 [CUDA 13.2.1 组件清单](../scripts/cuda.lock)。版本和校验值取自 [NVIDIA Redist](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.1.json)。首次构建下载到 `${XDG_CACHE_HOME:-$HOME/.cache}/perfuse/cuda/13.2.1`，无需安装系统 Toolkit 或设置 `CUDA_ROOT`。不同 worktree 共享这一目录。升级时按新的 Toolkit 版本更新清单，保留旧版本直到没有构建引用它。

### AMD

安装 ROCm 7.1、hipcc、HIP 和 hipBLASLt。图像输入需要 libjpeg 开发包，可选 libpng 和 libwebp。

```sh
make ARCH=gfx1151
```

### 运行和安装

```sh
./build/perfuse --help
make test
make install ARCH=sm89
```

安装时沿用构建时的 `ARCH`。默认前缀为 `~/.local`，可用 `PREFIX=/opt/perfuse` 覆盖，打包可指定 `DESTDIR`。安装时优先使用系统运行库，缺少的依赖放在安装目录内，详见[安装说明](../README.md#安装)。开发和安装后均无需设置 `LD_LIBRARY_PATH`。

`make clean` 仅删除当前 worktree 的开发构建产物。实验和日志放在 `tmp/`，发布包放在 `dist/`。Blood 缓存使用 `blood cache prune --dry-run` 预览清理范围。

### 发布包的 glibc 基线

CUDA 发布构建在 Ubuntu 22.04 容器中使用 Debian 10 的 glibc 2.28 sysroot。发布脚本让 CUDA 宿主编译和 Blood 链接使用同一套头文件、启动对象和 GCC 8 运行库，检查最终 ELF 引用的符号版本，并用 sysroot 内的动态加载器和 CUDA 运行库执行启动检查。发布包不附带 glibc。

AMD 发布包保留 glibc 2.35 基线。ROCm 7.1 的 HIP 和 HSA 运行库本身就引用了 GLIBC_2.34。日常 `make` 和 `make install` 使用本机工具链，跨系统部署请使用对应架构的发布包。

### SM120 远程测试

从仓库根目录运行 `docker build -f tests/Dockerfile.sm120 -t perfuse-sm120:verified .`，然后执行 `bash tests/sm120.sh SSH_HOST`。远端需有驱动、rsync 和 `~/perfuse-sm120/draft` 测试模型。脚本同步测试程序及匹配的 CUDA 动态库，不依赖远端系统 Toolkit。

## 设计边界

Blood 管理请求、调度和模型生命周期。GPU 后端按设备和权重选择计算方式。两侧通过 C ABI 传递句柄、缓冲区和状态码，避免让调用方依赖 C++ 对象布局或异常机制。

- [模型能力](../pkg/core/README.md) 决定执行路径。不同架构可以使用不同的缓存和调度策略。
- [HTTP 与模型协议](../pkg/api/README.md) 分开演进，让新模型能复用现有客户端。
- [架构契约](../pkg/engine/src/architecture_contract_tests.blood) 在 CPU 上验证行为边界。设备数值、显存和吞吐需要[独立实测](../benchmarks/README.md)。

## 发布

PR 运行 [CI](../.github/workflows/ci.yml)。完整 GPU 构建成本较高，仅新建正式版本标签 `vX.Y.Z` 时触发[发布工作流](../.github/workflows/release.yml)。各架构独立打包，用户只需下载目标平台的产物。
