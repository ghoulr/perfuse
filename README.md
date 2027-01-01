# Perfuse

Perfuse 在一台 Linux 主机上提供 OpenAI 兼容的推理接口。你可以用单张 GPU 运行图文聊天和向量检索模型，也可以单独启动文件转写或实时字幕服务。四种任务可以共用一个端口。

## 安装

从 [GitHub Releases](https://github.com/ghoulr/perfuse/releases) 的同一个版本下载 **一个** Linux x86_64 压缩包和 `SHA256SUMS`。需要 glibc 2.35 或更新版本。若目标版本没有对应的包，请按[源码构建指南](docs/development.md)安装。

| 硬件 | 压缩包后缀 | 运行环境 |
| --- | --- | --- |
| GeForce RTX 40xx | `sm89.tar.zst` | 支持 CUDA 13.2 的 NVIDIA 驱动 |
| GeForce RTX 50xx | `sm120.tar.zst` | 支持 CUDA 13.2 的 NVIDIA 驱动 |
| AMD Strix Halo | `gfx1151.tar.zst` | ROCm 7.1、匹配的 hipBLASLt 算子数据、提供 GLIBCXX 3.4.30 的 libstdc++ |

在只放这两个文件的目录中运行以下命令。解压需要 GNU tar 和 zstd。

```sh
sha256sum --check --ignore-missing SHA256SUMS &&
  tar --zstd -xf perfuse-*-linux-x86_64-*.tar.zst &&
  install -Dm755 perfuse-*-linux-x86_64-*/perfuse "$HOME/.local/bin/perfuse"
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

[CLI 与 YAML 配置](docs/configuration.md) · [Qwen、GLM 与 LoRA](docs/models.md) · [显存与投机解码](docs/tuning.md) · [开发与构建](docs/development.md) · [性能基准](benchmarks/README.md)
