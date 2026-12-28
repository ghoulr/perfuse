# Perfuse

Perfuse 是面向单卡本地部署的 OpenAI 兼容推理服务。控制面由 Blood 编写，负责 HTTP 服务、分词、连续批处理调度和资源生命周期管理；原生 CUDA 后端负责模型推理、采样、投机解码与 KV 缓存。

## 核心特性

- **单一可执行文件**：`perfuse` 提供完整的 OpenAI 兼容 API（`/v1/chat/completions`、`/v1/completions`、`/v1/audio/transcriptions`、`/v1/realtime?intent=transcription`、`/v1/models`、`/health`）。
- **已验证模型**：RTX 4090 上验证了 **Qwen4-35B-A3B**（推荐 EXL3-v3 3.0 bpw 零卸载，支持量化 Engram 与原图视觉）和 **Qwen3-VL-4B**（BF16 / EXL3），并支持同进程加载 **Cohere Transcribe 2.0 Q5_K** 语音转写。
- **无损投机解码**：支持 **DFlash2** 块扩散草稿模型（`--draft-model`，推荐）和模型内置 **MTP**（`--mtp`），均支持贪心与随机采样的无损验收、历史匹配、CUDA Graph 和多路并发。
- **统一 KV 池与 1M 上下文**：单参数 `--kv-cache-tokens` 统一管理 GPU 活跃池与 Host Pinned L2 前缀缓存；配合 Qwen4 INT4 KV 可在单张 24 GiB 显卡上支持单序列 1M 上下文及跨会话多模态前缀复用。
- **自动弹性并发**：默认 `--concurrent auto`，根据可用显存与 KV 池容量动态接纳并发请求，空闲或执行视觉编码前自动回收工作池显存。

## 快速开始

### 构建

环境要求：Linux、Blood 0.0.22、CMake 3.20+、支持 CUDA 的 Clang、CUDA Toolkit 与 cuBLASLt（默认编译目标 `sm_89`）。设置 `CUDA_ROOT` 指向 CUDA 安装目录；如需图像输入，另确保 `NVJPEG_ROOT`（默认跟随 `CUDA_ROOT`）及 `libpng`/`libwebp` 可用，否则构建纯文本后端。

```sh
cmake -S pkg/backend_cuda/csrc -B pkg/backend_cuda/csrc/build \
  -DCUDA_ROOT="$CUDA_ROOT" -DNVJPEG_ROOT="${NVJPEG_ROOT:-$CUDA_ROOT}"
cmake --build pkg/backend_cuda/csrc/build
mkdir -p build
blood check && blood test
blood build server.main -o build/perfuse --release
export LD_LIBRARY_PATH="$PWD/pkg/backend_cuda/csrc/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### 启动服务

将 `MODEL` 设为完整的本地模型快照目录（Qwen4 35B 需包含独立的 Engram 数据）。主力验收配置为 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw` 零卸载（`--offload-mib 0`）。

最简启动：

```sh
build/perfuse --model "$MODEL" --port 8000
```

**24 GiB 单卡全功能推荐配置（RTX 4090）**——35B 零卸载 + DFlash2 投机解码 + 4M 统一 KV 池（128K GPU 热槽，支持单序列 1M 上下文）+ 原图视觉 + Cohere 语音同驻：

```sh
build/perfuse --model "$MODEL" --port 8000 \
  --draft-model "$DFLASH2_MODEL" \
  --kv-cache-dtype int4 --kv-cache-tokens 4M --gpu-kv-tokens 128K \
  --offload-mib 0 --vision --asr-model "$ASR_MODEL"
```

运行 `build/perfuse --help` 可查看完整参数与默认值。服务启动时会在 stderr 打印实际规划的上下文上限、KV 池分配、投机模式和可用显存（`free_mib`）。

### 验证请求

服务默认仅监听 `127.0.0.1:8000`（可用 `--host 0.0.0.0` 对外监听，`--model-id` 自定义模型名）：

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"法国的首都是哪里？"}],"temperature":0,"max_tokens":32,"stream":true}'
```

## 核心功能与配置

### 投机解码

Qwen4 支持两种无损投机解码方案（互斥，不可同时传入），`GET /health` 会实时返回验收统计：

- **DFlash2（推荐）**：`--draft-model DIR` 指向本地 DFlash2 权重目录（如 `incoai/Qwen4-35B-A3B-DFlash2`）。加载时自动跳过主模型内置的 `mtp.*` 权重，并行生成 7 个草稿 token 并做无损验收，显存开销与内置 MTP 接近，代码和长文本解码吞吐更高。
- **内置 MTP**：`--mtp`（等价 `--mtp auto`，根据接受率在 2～7 间自适应调整）或 `--mtp N`（固定 `1..7` 步），无需额外下载草稿模型。

两种 Qwen4 方案均支持：
- 贪心（`temperature: 0`）与随机采样（`temperature > 0`）的 GPU 端无损验收；
- 单路历史片段匹配（支持单轮最多 31 个历史候选）与 CUDA Graph 加速；
- 多路并发、前缀缓存以及带图请求在预填完成后的纯文本解码阶段。

此外，非 Qwen4 目标模型（如 Qwen3-VL，需 CUDA 12.8+、128 维注意力头、BF16/EXL3 且未启用 `--fp8`）保留了 `--draft-model ngram` 与 `--draft-model DIR`（匹配 Qwen3-VL 目标的 EAGLE3 草稿目录）入口。该路径**仅在整批全部采用贪心采样（`temperature: 0`）**、无惩罚参数（`presence_penalty`/`frequency_penalty` 为 `0`、`repetition_penalty` 为 `1.0`）、无结构化输出掩码、纯文本连续解码且并发路数不超过上限（`ngram` 限单路，EAGLE3 在 EXL3 下最多 8 路 / BF16 下最多 32 路）时触发投机解码；默认 `--temperature 1.0` 时仅维护历史并使用普通解码，其他不满足投机条件的步骤使用普通解码，EAGLE3 可能同时预热草稿缓存（该路径不汇报 `mtp_stats`）。

携带结构化输出约束（`response_format` / 强制 `tool_choice`）或批处理预算不足时自动回退普通解码。传 `--mtp 0` 或省略相关参数即可关闭投机解码。

### 统一 KV 缓存池与 1M 上下文

KV 缓存与前缀复用由一组统一参数控制（均支持 `K`/`M` 后缀，内部按 16-token 页对齐）：

| 参数 | 说明 |
| --- | --- |
| `--kv-cache-tokens SIZE` | 服务总 KV 缓存容量（GPU 热池 + Host Pinned L2 LRU），默认 `max(8K, max-seq-len)` |
| `--gpu-kv-tokens SIZE` | 可选 GPU 热槽预算；默认 `auto`（总池 `<= 256K` 全驻留 GPU，超过则默认 `64K`） |
| `--max-seq-len SIZE` | 单请求最大上下文长度；默认按模型上限与 KV 池自动推导（未设池时为 `4096`） |
| `--kv-cache-dtype fp16\|int4` | KV 存储精度；默认 `fp16`，Qwen4 可选 `int4` 以大幅降低显存占用 |
| `--no-prefix-caching` | 关闭跨请求 Radix Tree 前缀复用（测冷启动预填耗时时使用） |

**前缀复用**：默认开启统一 Radix Tree 状态缓存。多轮对话或跨会话切换时，客户端照常发送完整历史即可自动命中精确末尾 KV 与循环状态（响应 `usage.prompt_tokens_details.cached_tokens` 报告命中数）；命中的历史图片会跳过解码与 ViT 编码。超出活跃池的 KV 容量会自动作为 Host Pinned L2 冷缓存按需分配。

**256K 与 1M 上下文示例**：

```sh
# 256K 全 GPU 共享池（Qwen4 INT4 KV，约 1.6 GiB 显存）
build/perfuse --model "$MODEL" --kv-cache-dtype int4 --kv-cache-tokens 256K

# 1M 单序列上下文（自动启用 64K GPU 热槽 + Host Pinned 两级分层 KV）
build/perfuse --model "$MODEL" --kv-cache-dtype int4 --kv-cache-tokens 1M --draft-model "$DFLASH2_MODEL"

# 4M 统一池 + 128K GPU 热槽（1M 活跃分层池 + 3M Host L2 前缀缓存）
build/perfuse --model "$MODEL" --kv-cache-dtype int4 --kv-cache-tokens 4M --gpu-kv-tokens 128K --draft-model "$DFLASH2_MODEL"
```

> 启用 1M 分层 KV 时，全量 INT4 KV 驻留主机锁页内存（10 层约 5.6～6.2 GiB RAM，启动前会自动校验可用内存并快失败），QSA 索引常驻 GPU，热块由 GPU 自动按需换入。在 24 GiB 显卡上同时运行 35B + 视觉 + 语音时，建议观察启动日志中的 `free_mib`，显存紧张时可适当降低 `--gpu-kv-tokens` 或设置 `--image-max-pixels 2097152`。

### 并发与可选加速

- **弹性并发**：默认 `--concurrent auto`，调度器依据显存余量与 KV 池动态调节并发路数，并自动命中分桶解码 CUDA Graph；也可用 `--concurrent N` 显式设硬上限。`--max-queue N` 限制在途总请求数（默认 `64`，超限返回 HTTP 429）。
- **近似 INT8 预填（可选）**：`--int8-prefill`（默认关闭，仅适用于 Qwen4 EXL3，与 `--fp8` 互斥）按**本步整批总 token 数**触发：当单步总 token 数 `>= 256`、步内至少有一条序列处于预填（`q_len > 1`）、非投机验收且本步无图像输入时启用 INT8 投影加速（多条较短预填合批累计达到 256 token 也会触发；若将 `--max-batched-tokens` 设低于 256，单条长输入同样不会触发）。可明显降低长输入 TTFT，但会轻微改变预填数值精度，纯解码与投机验收精度不变。
- **权重卸载（实验性）**：默认 `--offload-mib 0`（零卸载，全部主干专家常驻 GPU，量化 Engram 独立映射至主机内存）。显存受限时可传入正数 `--offload-mib N` 将部分权重卸载到主机内存。

### 图像输入

35B 需传入 `--vision` 启用视觉编码器（约增加 950 MiB 常驻显存，要求构建时启用 nvJPEG）；4B 会自动加载可用的视觉权重。支持基线/渐进式 JPEG、PNG 和 WebP，图片可通过 `data:image/...;base64,...` 内联传入，或通过 `--image-dir` 指定本地白名单目录传文件名：

```sh
build/perfuse --model "$MODEL" --vision --image-dir "$IMAGE_DIR" --port 8000

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":[
    {"type":"image_url","image_url":{"url":"photo.jpg"}},
    {"type":"text","text":"请描述这张图片。"}
  ]}],"temperature":0,"max_tokens":64}'
```

显存紧张时可用 `--image-max-pixels 2097152` 限制单张送入视觉编码器的分辨率（默认 `0` 表示沿用模型上限；以 4K 图为例，默认约 8,160 图像 token，设此上限后降至约 1,980 token）。

### 工具调用与结构化输出

`/v1/chat/completions` 支持：

- **函数工具调用**：传入 `tools` 定义，支持 `tool_choice` 为 `auto`（默认）、`none`、`required` 或指定函数，支持流式增量 `delta.tool_calls` 与多轮工具回传（服务端不执行工具，请在收到 `finish_reason: "tool_calls"` 后执行并追加 `role: "tool"` 消息）。
- **思考控制**：默认关闭思考；可通过 `reasoning_effort`（`off` / `low` / `high` / `xhigh`）或 `chat_template_kwargs.enable_thinking` 控制。
- **结构化输出**：支持 `response_format` 的 `json_object` 与 `json_schema` 语法约束解码。

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen4-35b-a3b","temperature":0,"max_tokens":128,
    "messages":[{"role":"user","content":"Check the weather in Tokyo in celsius."}],
    "tools":[{"type":"function","function":{
      "name":"get_weather","description":"Get current weather for a city.",
      "parameters":{"type":"object","properties":{
        "city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}
      },"required":["city"]}
    }}]
  }'
```

### 语音转写

传入 `--asr-model /path/to/cohere-transcribe-2-q5_k.gguf` 可在同一进程内同时提供 `/v1/audio/transcriptions` 语音转写服务（原生 CUDA 执行，任一模型加载失败立即退出）：

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F language=auto -F response_format=json \
  -F "file=@${WAV_FILE};type=audio/wav"
```

- **音频要求**：单声道、16 kHz、16 位 PCM WAV，最短 10 ms（160 采样点），请求体不超过 32 MiB（约 17 分钟）。35 秒（560,000 采样点）及以内直传单段推理；更长录音自动优先在静音处分段并平衡尾段，顺序复用后端资源后合并文本。
- **参数支持**：`language` 默认 `auto`（也支持 `zh`、`en` 等词表语言），`transcript_mode` 支持 `clean`（默认）和 `verbatim`，`response_format` 支持 `json` 和 `text`（暂不使用 `prompt` 词汇偏置）。
- **并发行为**：转写可与聊天/视觉并行执行；同一时刻处理 1 条转写请求，繁忙时返回 HTTP 503。

### 实时转写（WebSocket）

启用 `--asr-model` 后，连接 `ws://127.0.0.1:8000/v1/realtime?intent=transcription`。支持 OpenAI 实时转写的 `session.update` 和旧版 `transcription_session.update`。音频为 **24 kHz 单声道小端 PCM16**，去掉 WAV 头后按块 Base64 编码。服务端重采样到 16 kHz，使用本地 Cohere 模型。兼容的模型名（如 `gpt-live-transcribe`、`gpt-4o-transcribe`、`whisper-1`）均映射到该模型。

- 默认使用简单能量 VAD，保留 300 ms 前缀，静音 500 ms 后提交，连续讲话约每 3 秒切段。客户端应持续发送静音帧，停止采集时可用 `input_audio_buffer.commit` 提交尾音。通过 `session.update` 切换到 `gpt-live-transcribe` 时，省略 `turn_detection` 会进入手动模式，需要自动切段时请显式传入 `{"type":"server_vad"}`。
- 未开启预览时，每段先收到 `input_audio_buffer.committed`，随后收到一次完整的 `conversation.item.input_audio_transcription.delta` 和 `.completed`。展示最终字幕时只取 `.completed.transcript`，用 `item_id` 和 `previous_item_id` 关联各段。转写失败返回 `.failed`，请求错误返回 `error`。
- 设置 `audio.input.turn_detection` 为 `null` 可按客户端节奏手动提交，每段 10 ms 至 35 秒。`input_audio_buffer.clear` 丢弃未提交的音频。最多同时连接 8 路，120 秒无收发自动断开。推理与文件转写共用同一个 ASR 后端。

**边说边预览，松手后定稿**。在 `session` 顶层设置 Perfuse 扩展 `"live_preview": true`，并将 `audio.input.turn_detection`（旧版为 `session.turn_detection`）设为 `null`。每次提交最多 120 秒。适用于支持用终稿替换临时文本的客户端。

- 首次积累 3 秒音频后，从本次录音开头识别至当前，之后按上次预览覆盖的录音时长调整全文刷新间隔。未满 15 秒时每 0.5 秒刷新，15 至 30 秒每 1 秒刷新，30 至 60 秒每 2 秒刷新，满 60 秒后每 3 秒刷新。扩展事件 `conversation.item.input_audio_transcription.preview` 的 `transcript` 是当前完整草稿，按 `item_id` 替换显示，不能追加。短录音可能直接定稿。每个连接最多有一次预览在排队或执行，繁忙时跳过中间预览。
- 停止录音时发送 `input_audio_buffer.commit`。服务端保留全部音频，提交后按文件转写流程重新识别，超过 35 秒时在低能量位置分段。收到 `.completed` 后，用 `transcript` **替换**该条目的全部预览，再送去润色。若发送 `input_audio_buffer.clear`，客户端也应清除对应预览。

使用 OpenAI Python SDK（已验证 3.76.1）按 100 ms 分块发送一段不超过 35 秒的原始音频，手动提交并读取最终文本：

```python
import asyncio
import base64
from pathlib import Path
from openai import AsyncOpenAI

async def main():
    pcm = Path("speech.pcm").read_bytes()
    async with AsyncOpenAI(api_key="local", websocket_base_url="ws://127.0.0.1:8000/v1") as client:
        async with client.realtime.connect(extra_query={"intent": "transcription"}) as ws:
            await ws.session.update(session={
                "type": "transcription",
                "audio": {"input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": "cohere-transcribe-2.0", "language": "zh"},
                    "turn_detection": None,
                }},
            })
            for i in range(0, len(pcm), 4800):
                chunk = base64.b64encode(pcm[i:i + 4800]).decode("ascii")
                await ws.input_audio_buffer.append(audio=chunk)
            await ws.input_audio_buffer.commit()
            async for event in ws:
                if event.type == "conversation.item.input_audio_transcription.completed":
                    print(event.transcript)
                    break
                if event.type in ("error", "conversation.item.input_audio_transcription.failed"):
                    raise RuntimeError(event.error.message)

asyncio.run(main())
```

### 默认生成参数

以下参数均可在启动时设为服务默认值，单个 HTTP 请求传入对应字段时会覆盖启动值：

| 启动参数 | HTTP 字段 | 默认值与范围 |
| --- | --- | --- |
| `--temperature` | `temperature` | `1.0`（范围 `0..2`，`0` 为贪心解码） |
| `--top-p` | `top_p` | `1.0`（范围 `(0, 1]`） |
| `--top-k` | `top_k` | `0`（不限制） |
| `--presence-penalty` | `presence_penalty` | `0.0`（范围 `[-2, 2]`） |
| `--frequency-penalty` | `frequency_penalty` | `0.0`（范围 `[-2, 2]`） |
| `--repetition-penalty` | `repetition_penalty` | `1.0`（`> 0`） |
| `--seed` | `seed` | `0`（随机；需复现时指定非零值） |
| `--max-tokens` | `max_tokens`、`max_completion_tokens` | 聊天 `512`，续写 `256`（两者同传优先后者） |

## 测试与基准

Blood 控制面与调度器测试：

```sh
blood check && blood test
```

可设置 `PERFUSE_QWEN4_TOKENIZER` 指向真实的 Qwen4 词表文件，再运行 `BLOOD_NO_VERDICT_CACHE=1 blood test -k Qwen4-sized`。默认使用内置测试词表。

原生 CUDA 数值与集成测试请串行运行，避免多个进程争用显存。设置 `DFLASH2_MODEL` 指向草稿模型目录可额外校验真实权重。并发、投机解码、DFlash2 和 Q5_K 的计时基准通过 `--bench` 开启。

```sh
cmake --build pkg/backend_cuda/csrc/build --target \
  check_qwen4_kv check_dflash2 check_speculative check_concurrent check_state_cache check_logit_mask check_q5_k

pkg/backend_cuda/csrc/build/test_cuda_qwen4_kv
pkg/backend_cuda/csrc/build/test_cuda_dflash2
pkg/backend_cuda/csrc/build/test_cuda_speculative
pkg/backend_cuda/csrc/build/test_cuda_concurrent
pkg/backend_cuda/csrc/build/test_cuda_state_cache
pkg/backend_cuda/csrc/build/test_cuda_logit_mask
pkg/backend_cuda/csrc/build/test_cuda_q5_k --gguf "${ASR_MODEL:?请设置 GGUF 文件路径}"
```

完整的 HTTP 吞吐、延迟、前缀复用、回答质量与语音转写实测记录见 [benchmarks/README.md](benchmarks/README.md)。
