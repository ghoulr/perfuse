# Perfuse

Perfuse 在一台 Linux 主机上提供 OpenAI 兼容的推理接口。你可以用单张 GPU 运行图文聊天和向量检索模型，也可以单独启动文件转写或实时字幕服务。四种任务可以共用一个端口。

## 安装

Linux x86_64 需要 Bash、curl、GNU tar、zstd、xz 和 sha256sum。AMD 还需要 binutils。

| GPU | 架构 | 最低 glibc | 驱动要求 |
| --- | --- | --- | --- |
| GeForce RTX 40 系列 | `sm89` | 2.28 | 支持 CUDA 13.2 |
| GeForce RTX 50 系列 | `sm120` | 2.28 | 支持 CUDA 13.2 |
| AMD Strix Halo | `gfx1151` | 2.35 | amdgpu，可访问 `/dev/kfd` 和渲染节点 |

安装脚本自动识别 GPU，补齐缺少的运行库，默认安装到 `~/.local`。

```sh
curl -fsSLo install.sh https://raw.githubusercontent.com/ghoulr/perfuse/master/install.sh
bash install.sh
export PATH="$HOME/.local/bin:$PATH"
perfuse --help
```

## 启动聊天服务

以 RTX 4090（24 GiB）为例，用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 下载 [Mia 的 Qwen4-35B-A3B EXL3 v3 3.0 bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw) 并启动服务。

```sh
MODEL="$HOME/models/Qwen4-35B-A3B-EXL3-v3-3.0bpw"
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw --local-dir "$MODEL"
perfuse serve --model "Qwen4-35B-A3B=$MODEL"
```

服务默认监听 `127.0.0.1:8000`，客户端使用的模型名为 `Qwen4-35B-A3B`。已有完整快照时，将 `MODEL` 指向本地目录并跳过下载。

在另一终端可以用内置题集测量单路生成速度和首字延迟。

```sh
perfuse bench solo --model Qwen4-35B-A3B --cases short_chat --output solo.json
```

## 选择任务

每种任务最多加载一个模型。重复使用 `--model` 可以组合任务，生成模型可挂载多个 LoRA。服务只开放已配置任务的接口，始终提供 `GET /health` 和 `GET /v1/models`。

| 任务 | 接口 | 使用指南 |
| --- | --- | --- |
| `generate`（默认） | `/v1/chat/completions`、`/v1/completions` | [图片、工具与结构化输出](docs/api.md) |
| `embed` | `/v1/embeddings` | [文本和图文向量](docs/models.md#图文向量) |
| `transcribe` | `/v1/audio/transcriptions` | [文件转写](docs/speech.md#语音转写) |
| `realtime` | `/v1/realtime?intent=transcription` | [WebSocket 实时转写](docs/speech.md#实时转写websocket) |

[CLI 与 YAML 配置](docs/configuration.md) · [Qwen、GLM 与 LoRA](docs/models.md) · [显存与投机解码](docs/tuning.md) · [性能基准](benchmarks/README.md)

## 开发

安装 [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28)、GNU Make、CMake 3.20+ 和 patchelf。

- NVIDIA 推荐使用 Clang 23.1.8+ 和 clang-linker-wrapper，首次构建自动下载 CUDA。
- AMD 需要 ROCm 7.1、hipcc、HIP 和 hipBLASLt。

在仓库根目录按上表选择架构。

```sh
export ARCH=sm89
make
./build/perfuse --help
make test
```

用 `make install` 安装，`make clean` 清理构建产物。详见[构建指南](docs/development.md)。
