# Perfuse

Perfuse 是面向单卡本地推理的 OpenAI 兼容服务。Blood 负责请求、分词、调度和资源所有权，原生 CUDA 后端执行模型、采样和 KV 缓存操作。

目前在 RTX 4090 上验证了 Qwen4-35B-A3B EXL3、Qwen3-VL-4B BF16 和 EXL3 的文本与 JPEG 输入。35B 支持量化 Engram、可选的 MTP 投机解码，以及 Solo 模式下的单份可复用纯文本前缀快照（可用 `--no-prefix-caching` 关闭）。服务还可同时加载 Cohere Transcribe 2.0 Q5_K 做语音转写。

## 构建

在 Linux 上使用 Blood 0.0.22、CMake 3.20+、支持 CUDA 的 Clang、CUDA Toolkit 和 cuBLASLt。默认编译目标为 `sm_89`。设置 `CUDA_ROOT` 指向包含头文件和库的 CUDA 安装目录。若 nvJPEG 单独安装，另设 `NVJPEG_ROOT`。找不到 nvJPEG 时仅构建文本后端。

```sh
cmake -S pkg/backend_cuda/csrc -B pkg/backend_cuda/csrc/build \
  -DCUDA_ROOT="$CUDA_ROOT" -DNVJPEG_ROOT="${NVJPEG_ROOT:-$CUDA_ROOT}"
cmake --build pkg/backend_cuda/csrc/build
mkdir -p build
blood check
blood test
blood build cli.main -o build/perfuse-cli
blood build server.main -o build/perfuse-server
export LD_LIBRARY_PATH="$PWD/pkg/backend_cuda/csrc/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## 运行

将 `MODEL` 设为完整的本地模型快照目录，包括独立的 Engram 数据。35B 使用 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB`，显存紧张时可改用 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw`。两者均使用量化 Engram，主模型专家的量化精度不同。以下两条命令依次运行。

```sh
build/perfuse-cli --model "$MODEL" --prompt "法国的首都是哪里？" --max-tokens 32
build/perfuse-server --model "$MODEL" --port 8000
```

运行 `build/perfuse-server --help` 或 `build/perfuse-cli --help` 可直接查看启动参数和默认值。服务启动时会打印实际可用的单请求上下文上限、分块、队列上限和前缀复用设置。

### 24 GiB 单卡同时运行 35B 和语音

日常聊天可从 24GB 版的 32K 配置开始。将 `MODEL` 和 `ASR_MODEL` 分别设为 EXL3 快照目录和 Cohere Q5_K 的 GGUF 文件。加载 JPEG 编码器需要启用 nvJPEG。

```sh
build/perfuse-server --model "$MODEL" --mode solo --port 8000 \
  --asr-model "$ASR_MODEL" --vision --draft-model mtp --temperature 0 \
  --kv-cache-dtype int4 --max-seq-len 32768 --max-batched-tokens 2048 \
  --offload-mib 1728 --record-draft-stats
```

下表列出与这条命令配套的四组启动参数。均保留原始 3840×2160 JPEG 网格。长对话优先考虑 3.0 bpw 版，替换 `MODEL` 时要同时切换对应的卸载量。3.0 bpw 版的主干专家精度更低，选用前可参考[回答质量抽样](benchmarks/README.md#35b-两份权重的抽样检查)。

| 权重 | `--max-seq-len` | `--offload-mib` | GPU 之外的权重（不含 Engram） |
| --- | ---: | ---: | --- |
| 24GB 版 | 32768 | 1728 | 输入词嵌入、27 层视觉投影 |
| 3.0 bpw | 32768 | 0 | 无 |
| 3.0 bpw | 262144 | 970 | 输入词嵌入 |
| 24GB 版 | 262144 | 4352 | 输入词嵌入、视觉投影和部分 MoE 专家 |

实测使用一张 RTX 4090，在启动服务前将桌面等已有占用补至约 2,305 MiB。这个方法只模拟显存占用。各组实测见[双模型同驻](benchmarks/README.md#双模型同驻)。桌面渲染负载、并发图片数量和实际峰值会影响余量。启动时检查 `free_mib`，再用自己的长输入和大图核对峰值。若显存吃紧，可先限制图片分辨率或缩短上下文，再考虑移走更多专家。卸载需要相应的页锁定主机内存。

### 调度模式

默认的 `--mode solo` 优先推进第一条请求，第二条可同时运行，后续请求依次排队。指定 `--max-num-seqs 1` 可限制为单路。若希望同时处理更多请求，使用 `--mode parallel`，默认最多 16 路连续批处理，可通过 `--max-num-seqs` 调整。两种模式都用 `--max-queue` 限制在途请求总数，默认 64，超过上限返回 HTTP 429。

使用 35B 模型自带的 MTP 层时，按以下方式启动 Solo 服务，并在请求中设 `temperature: 0`。

```sh
build/perfuse-server --model "$MODEL" --mode solo --draft-model mtp --port 8000
```

单路且无人排队时，Solo 从每轮 3 个候选 token 开始，根据近期的验收情况在 2～4 个之间调整。连续两轮各有至少 3 个候选且全部通过时，可扩展到 7 个。剩余预算还会限制候选数。CUDA 12.8 及以上版本先在最近 32K 个 token 中查找与当前末尾完全相同的 24 个 token，命中时尝试沿用其后文，否则由 MTP 层提议。两种提案都由主模型逐个核对，服务只发送已确认的结果。

采样、双路或预算不足时自动走普通解码。省略 `--draft-model mtp` 即关闭投机解码，CLI 和 Parallel 模式不接受该选项。

要固定每轮草稿数，在 `--draft-model mtp` 后加 `--num-draft-tokens 4`。可选 1～7，另有 1 个主模型输出，所以固定 4 个草稿时 `--max-batched-tokens` 至少为 5。加上 `--dynamic-draft` 则把指定数量作为动态上限。两种设置都会根据剩余生成长度、上下文和可用 KV 页缩短最后几轮。

加上 `--record-draft-stats` 后，`GET /health` 增加 `mtp_stats`，从本次启动开始累计验证轮数 `rounds`、实际提议数 `drafted_tokens`、主模型接受数 `accepted_tokens` 和最大单轮草稿数 `max_drafts_seen`。计数涵盖 MTP 和历史匹配的候选，不含主模型额外输出的 token。验收率为接受数除以提议数。遇到结束符或客户端断开时，已完成的验证仍计入统计。

以下参数只控制 `--draft-model mtp` 如何选候选。调整时可同时观察验收率和端到端耗时。

| 参数 | 默认行为 | 可用范围 |
| --- | --- | --- |
| `--ngram-size` | CUDA 12.8+ 匹配 24 个 token，旧版本跳过查找 | 1～128，设为 0 关闭历史匹配。不会关闭模型本身的 Engram |
| `--ngram-window` | 在距离当前末尾最多 32,768 个 token 内查找匹配的末尾位置 | 正整数，最大 2,147,483,647。关闭匹配时省略 |
| `--mtp-vocab-blocks` | 兼容的 6-bit mul1 输出层在首轮后动态挑选 192 个词表块，每块 128 个 token | 这两份 35B 权重可选 1～1,939，设为 0 始终使用完整词表 |

主模型始终对完整词表做贪心验收。若要单测 MTP 层本身，可指定 `--ngram-size 0 --mtp-vocab-blocks 0`。显式开启历史匹配需要用 CUDA Toolkit 12.8 或更新版本构建。

### 生成参数

服务和 CLI 都可在启动时设置以下参数。服务端按字段读取请求，省略或传 `null` 时沿用启动值。聊天或续写请求同时传入 `max_completion_tokens` 和 `max_tokens` 时，优先采用前者。参数值仍受上下文和 KV 容量限制。

| 启动参数 | HTTP 字段 | 默认值与含义 |
| --- | --- | --- |
| `--temperature` | `temperature` | 服务为 1，CLI 为 0。取值 0～2，0 使用贪心解码 |
| `--top-p` | `top_p` | 默认 1，须大于 0 且不超过 1 |
| `--top-k` | `top_k` | 默认 0，即不限制候选数量 |
| `--seed` | `seed` | 默认 0，随机初始化。需要复现时显式指定非零种子 |
| `--max-tokens` | `max_tokens`、`max_completion_tokens` | 聊天默认 512，续写 256，CLI 128 |

双模型示例将服务温度设为 0，符合条件的单路请求会使用 MTP。转写后润色若需要采样，可单独在聊天请求中传 `"temperature": 0.1, "top_p": 0.9`。该请求走普通采样，其他请求仍继承启动值。

### 多轮对话

35B Solo 默认保留一份纯文本预填快照。客户端照常发送完整历史。引擎对比开头的 token，在 KV 页、预填分块和 QSA 池都对齐的最后一个完整边界恢复循环状态，至少重算末尾一个 token。修改快照覆盖的内容、物理页被回收或显存不足时会重新预填。带图请求和 Parallel 模式跳过这份快照。

快照可跨请求命中，适合单用户本地服务。要测冷启动后的完整预填时间，或避免不同请求共享前缀，请使用 `--no-prefix-caching`。

### 请求示例

服务默认只监听本机。用 `--model-id` 覆盖自动选择的模型名。以下示例使用 35B 的默认名称。

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"法国的首都是哪里？"}],"temperature":0,"max_tokens":32,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}'
```

`--max-seq-len` 控制单条序列的上下文上限，服务端默认 4096 个 token，CLI 默认 2048 个 token。服务端默认给共享 KV 池分配至少 512 个块，每块 16 个 token。上下文超过 8192 时，池会自动扩大到能容纳一条完整序列，向上取整到整块。设置 32K 上下文会分配 2048 块，256K 会分配 16,384 块。请为增加的 KV 池预留显存。

可以显式设置 `--num-kv-blocks` 调整共享池。若小于一条完整序列所需的块数，实际单请求上限为块数乘 16。若要多条长请求同时推进，可以增大共享池。启动日志会显示块数和实际的单请求上限。

### 35B 长上下文

CLI 和服务端默认使用 `--kv-cache-dtype fp16`。Qwen4 的 256 维注意力头可选 `--kv-cache-dtype int4`，主模型和 MTP 共用这一设置。每 32 个元素存一组缩放和最小值，单个 K 或 V 向量由 512 字节减到 160 字节。QSA 索引保持 FP16。量化可能改变生成内容，分块和混合批次也会影响浮点舍入。

下面的配置给 35B 文本推理分配 262,144 个 token 的共享池。10 层 K/V 共占 1,600 MiB，QSA 每 4 个 token 保留一个池化键，共占 160 MiB。开启 MTP 后，还需为草稿层分配 176 MiB。各序列只保留用于跨块计算和回滚的短历史。模型权重、临时工作区和其他状态另计。单个长请求可能占满池，第二条请求需等待空闲块。

```sh
build/perfuse-server --model "$MODEL" --mode solo --kv-cache-dtype int4 \
  --max-seq-len 262144 --max-batched-tokens 256
```

可用 `cmake --build pkg/backend_cuda/csrc/build --target check_qwen4_kv` 构建数值测试，再运行 `pkg/backend_cuda/csrc/build/test_cuda_qwen4_kv`。测试涵盖量化、MTP 回填、分页注意力和 256K 末端的 CUDA Graph 重放。

### 35B 权重卸载

`--offload-mib` 给出希望节省的权重显存（MiB），默认 `0`。CLI 和服务端按以下顺序卸载，实际节省量取决于完整层和专家的大小。计算始终在 GPU 上执行。量化 Engram 使用独立的主机文件映射，和这个开关无关。

1. `--offload-mib 970` 把 35B 的整个输入词嵌入放到页锁定主机内存。GPU 通过 PCIe 直接读取需要的行。非零目标必须至少容纳这张表。
2. 启用视觉且目标更高时，先将末尾若干个视觉层的大投影权重放在主机。仅在编码图片时，通过媒体流分次上传到复用的暂存区。以这份模型为例，目标 `1728` 会卸载 27 层，计入约 9.5 MiB 暂存区后共节省约 1,745 MiB。代价是每张图多传约 784 MiB。
3. 未启用视觉或上述两步仍不够时，按完整 MoE 专家卸载压缩权重。此时 Blood 才扫描分片头部和主干路由权重。每层优先卸载路由权重行的绝对值之和（L1 范数）较小的专家，各层轮流分配。这个值只能估计专家的访问频率。分配在加载时确定，命中已卸载专家时仍有 PCIe 开销。

对于 24GB 版 256K、卸载 4,352 MiB 的配置，长预填会将一层的主机专家权重连续上传到 GPU，在当前层计算时预取下一层。只有当最大批量可达 1,024 个 token、卸载量足够覆盖各层且能满足净节省目标时，才分配双缓冲区。短批次、逐 token 解码和草稿验证直接按需读取页锁定权重。将 `--max-batched-tokens` 设为 512 可避免专家暂存开销，长文首次预填会更慢。

CLI 和服务端在模型加载完成后将 CUDA 报告的整卡可用显存 `free_mib` 和总显存 `total_mib` 写到标准错误。驱动预留会使这里的总量小于 `nvidia-smi` 显示的物理容量。启用卸载时，日志还会列出输入词嵌入、视觉层和专家的卸载量。看 `experts` 就能确认有多少个主模型专家放在主机上。`staging_mib` 包含视觉暂存区、专家双缓冲区和附加的专家指针表。`saved_mib` 按实际卸载的权重字节数扣除上述暂存开销后计算，各项分别向下取整到 MiB。加载后的剩余显存还要留给预填、CUDA Graph、图片处理和其他应用，运行时可能继续下降。

### JPEG 输入

35B 服务端通过 `--vision` 加载视觉编码器。该选项要求构建时启用 nvJPEG，在 4K 上下文下实测增加约 950 MiB 常驻显存。CLI 传入 `--image` 时自动启用。4B 仍默认加载可用的视觉编码器。图片请求走普通解码，同一服务中的纯文本请求仍可使用 MTP。

支持 8 位基线灰度或 RGB JPEG。服务端接受 `data:image/jpeg;base64,...` 或 `--image-dir` 目录下的单个文件名。多张图片按消息内容中的顺序传入。把 `IMAGE_DIR` 指向含有 `photo.jpg` 的目录，再分别运行服务端和客户端命令。

```sh
build/perfuse-server --model "$MODEL" --vision --image-dir "$IMAGE_DIR" --port 8000

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":[
    {"type":"image_url","image_url":{"url":"photo.jpg"}},
    {"type":"text","text":"请描述这张图片。"}
  ]}],"temperature":0,"max_tokens":64}'
```

显存紧张时，CLI 和服务端都可指定 `--image-max-pixels 2097152`，限制每张图送入视觉编码器的分辨率。默认 `0` 沿用模型上限，非零范围为 65,536～16,777,216。输入 JPEG 仍以原始尺寸解码，GPU 按 32 像素网格缩放后再编码。以 3840×2160 为例，默认占 8,160 个图像 token，设置上述上限后为 1,980 个。较小的网格可降低编码显存和耗时，也可能丢失小字细节。

### Qwen4 工具调用

`/v1/chat/completions` 支持函数工具和多轮调用。使用 `tools` 提供定义，`tool_choice` 默认 `auto`，设为 `none` 可关闭本轮调用。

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

调用时，非流式响应在 `message.tool_calls` 中给出函数名、调用 ID 和 JSON 字符串参数，流式响应在 `delta.tool_calls` 中给出对应内容。客户端应等到 `finish_reason` 为 `tool_calls` 后再核对参数并执行工具，以免执行被截断的请求。随后将完整的 assistant 消息和带相同 `tool_call_id` 的 `role: "tool"` 结果追加到历史。服务端不会执行工具。

默认关闭思考。可用 `reasoning_effort` 选择 `off`、`low`、`high` 或 `xhigh`。暂不支持强制调用、指定函数、`parallel_tool_calls: false`、`strict: true` 和非文本响应格式，传入这些选项会返回 HTTP 400。

## 同时提供语音转写

`--asr-model` 指向本地 Cohere Transcribe 2.0 Q5_K 的 GGUF 文件。同一进程用原生 CUDA 执行音频特征提取、48 层编码器和 8 层解码器。启动时加载并验证两个模型，任一加载失败就退出。省略该参数时仅提供语言模型。

可复用[上面的双模型服务](#24-gib-单卡同时运行-35b-和语音)，也可单独使用下面的 2K 配置。将 `ASR_MODEL` 指向 `cohere-transcribe-2-q5_k.gguf`，将 `WAV_FILE` 指向本地测试语音。

```sh
build/perfuse-server --model "$MODEL" --port 8000 --asr-model "$ASR_MODEL" \
  --num-kv-blocks 128 --max-seq-len 2048 --max-batched-tokens 128

curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F language=auto -F response_format=json \
  -F "file=@${WAV_FILE};type=audio/wav"
```

- 上传单声道、16 kHz、16 位 PCM WAV。每段 10 毫秒到 35 秒，multipart 请求体最多 2 MiB。
- 在针对 SM 8.0 及以上架构的构建中，编码器和交叉注意力的 KV 预计算对超过 8 行的 Q5_K 投影使用 Tensor Core。激活和解量化后的权重按 BF16 输入，使用 FP32 累加。较短的投影及逐 token 解码仍用 FP32。不同计算精度可能影响少数临界词的选择。
- 默认 `language=auto`、`transcript_mode=clean`，也可传入 GGUF 词表支持的语言代码（如 `zh`、`en`）及 `verbatim`。返回格式支持 `json` 和 `text`。当前不使用客户端的 `prompt` 做词汇偏置。
- 每次处理一条转写，繁忙时返回 503。聊天、模型列表和健康检查可同时使用。启用语音时，最大连接数为 `--max-queue` 加 16，默认 80。`/health` 报告服务已加载的后端，`/v1/models` 列出两个模型。
- 用 CUDA Toolkit 12.4 及以上构建时，音频和提示词一次上传，CUDA Graph 在设备端循环解码，结束后仅写回有效 token 及其数量。客户端断开时，已提交的编码会执行完，解码可在 token 边界停止。更早的工具包每 8 个 token 检查一次结束条件。

使用 CUPTI 13.0.85 分析长转写时，建议用图级跟踪。逐个跟踪循环里的 kernel 可能耗尽默认图缓冲区并报显存访问错误。若需要逐个跟踪，可在分析器初始化 CUDA 前调大 `CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE_DEVICE_GRAPHS`。

## 验证 GGUF 和 Q5_K

`pkg/gguf` 通过只读映射解析 GGUF v3，支持 F32、F16 和 Q5_K。CUDA 投影直接读取压缩块。以下命令将合成数据和 Cohere Transcribe 2 的实际权重与独立的 CPU 参考实现对照。这个测试只覆盖权重和投影。完整转写可用上面的 HTTP 请求验证。

```sh
cmake --build pkg/backend_cuda/csrc/build --target check_q5_k
pkg/backend_cuda/csrc/build/test_cuda_q5_k --gguf "${ASR_MODEL:?请设置 GGUF 文件路径}"
```

## 性能对照

[单路聊天](benchmarks/README.md)和[语音转写](benchmarks/README.md#语音转写)基准提供复现命令、计时方法和 RTX 4090 实测记录。
