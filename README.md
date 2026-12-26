# Perfuse

Perfuse 是面向单卡本地推理的 OpenAI 兼容服务。Blood 负责请求、分词、调度和资源所有权，原生 CUDA 后端执行模型、采样和 KV 缓存操作。

目前在 RTX 4090 上验证了 Qwen4-35B-A3B EXL3、Qwen3-VL-4B BF16 和 EXL3 的文本与图像（JPEG / 渐进式 JPEG / PNG / WebP）输入。35B 支持量化 Engram、通用 MTP 投机解码（`B >= 1`、`T >= 0` 无损拒绝采样、并发批量子集 `draft_head` 与 Batch CUDA Graph、带图后纯文本解码）、`B = 1..16` 并发纯解码分桶 CUDA Graph 与混批预填快路径、单序列 **1M 上下文 GPU 自主两级分层 INT4 KV（`--gpu-kv-blocks`）**、全 GPU 常驻采样惩罚、以及基于统一 Radix Tree 与 GPU L1 / Host Pinned L2（`--host-cache-tokens`）的多会话与多模态前缀缓存（可用 `--no-prefix-caching` 关闭）。服务还可同时加载 Cohere Transcribe 2.0 Q5_K 做语音转写。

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

将 `MODEL` 设为完整的本地模型快照目录，包括独立的 Engram 数据。当前以 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw`（零卸载，`--offload-mib 0`）作为主力开发与验收配置，全部主干专家驻留 GPU，量化 Engram 按设计独立映射。以下两条命令依次运行。

```sh
build/perfuse-cli --model "$MODEL" --prompt "法国的首都是哪里？" --max-tokens 32
build/perfuse-server --model "$MODEL" --port 8000
```

运行 `build/perfuse-server --help` 或 `build/perfuse-cli --help` 可直接查看启动参数和默认值。服务启动时会打印实际可用的单请求上下文上限、分块、队列上限和前缀复用设置。

### 24 GiB 单卡同时运行 35B 和语音

将 `MODEL` 设为 EXL3 v3 的 **3.0 bpw** 快照目录，`ASR_MODEL` 设为 Cohere Q5_K 的 GGUF 文件。下面的 32K 配置启用动态 MTP、原图输入和语音，并发上限由 `--concurrent` 控制（默认 `1`，按需增大）。构建时需启用 nvJPEG。

```sh
build/perfuse-server --model "$MODEL" --concurrent=1 --port 8000 \
  --asr-model "$ASR_MODEL" --vision --draft-model mtp --temperature 0 \
  --kv-cache-dtype int4 --max-seq-len 32768 --max-batched-tokens 2048 \
  --offload-mib 0 --record-draft-stats
```

**性能基准只用 3.0 bpw，固定零卸载**。指定 `--offload-mib 0` 时，输入词嵌入、视觉投影和全部 MoE 专家驻留 GPU。两套权重的量化 Engram（约 9.84 GiB）均独立映射到主机内存，按 token 读取。参见[与 Seppia 的单模型对照](benchmarks/README.md#30-bpw-零卸载与-seppia-084)和[回答质量抽样](benchmarks/README.md#35b-回答质量抽样)。

**可选的长文本加速**。在 3.0 bpw 的服务或 CLI 命令中加 `--int8-prefill`，会改变预填精度，可能改变回答。默认关闭，与 `--fp8` 互斥。在单序列或含长预填的混合批次（总 token `>= 256`、`max_q_len > 1` 且无图像行）时启用以下优化，纯解码批次保持原精度不变。

- 至少 256 个 token 时，采用 5-bit mul1 的注意力投影、GDN 投影以及共享专家的门控和上投影使用 INT8 乘法与 INT32 累加。每 128 行为一组，不足一组的尾部沿用原投影精度。
- 同样从 256 个 token 起，SM 8.0 及以上设备上的常驻 3-bit mul1 路由专家可用 INT8 计算门控、上投影和下投影。要求隐藏维 2,048、专家中间维 512、每个 token 选择 8 个专家。分组计算时不足 128 个 token 的小块回到原精度。
- 至少 512 个 token 且支持融合上投影时，层间的四路残差流用 FP16 暂存，残差相加和归一化仍用 FP32。合并四路时复用已舍入到 FP16 的归一化结果。在 Engram 注入和最终输出前恢复 FP32 存储。

转换使用已有的 GPU 暂存区。加载时为符合条件的专家额外保存输入缩放向量的均方根，模型权重、解码、MTP 验收及 KV 格式不变。

把上面的 `--max-seq-len` 改为 `262144` 即可尝试 256K 共享池。[双模型同驻实测](benchmarks/README.md#双模型同驻)在 RTX 4090 上模拟已有占用 2,305 MiB，零卸载完成了长文取回、4K 原图读取和重叠转写，整卡采样峰值约 **24,006 MiB**。驱动也会预留显存，余量很小。建议先看加载日志中的 `free_mib`，再用实际长文和大图核对峰值。显存紧张时先缩短上下文或设置 `--image-max-pixels 2097152`。

### 并发控制与投机解码

服务采用单一统一连续批处理调度器，通过 `--concurrent=N`（同时兼容 `--concurrent N`，默认 `1`，`N >= 1`）控制同时活跃的请求上限，通过 `--max-queue` 限制在途请求总数（默认 `64`，超过上限返回 HTTP 429）。纯解码批次在 `B = 1..16`（覆盖 dense 与 QSA sparse）均自动命中分桶 CUDA Graph，混合预填与解码批次同样复用 QSA Tensor Core 评分与可选 INT8 预填快路径；开启 `--draft-model mtp` 时，`B == 1` 自动走单序列极速 Graph，`B ∈ [2, 8]` 自动对齐同批安全草稿宽度并命中按序列无损子集 `draft_head`、单次 Slab 上传与 Batch 投机 CUDA Graph。

使用 35B 模型自带的 MTP 层时，可在任意 `--concurrent=N` 下启用 `--draft-model mtp`，同时支持贪心（`temperature: 0`）与 `temperature > 0` 的 GPU 无损拒绝采样，以及带图请求预填完成后的纯文本解码投机：

```sh
build/perfuse-server --model "$MODEL" --concurrent=1 --draft-model mtp --port 8000
```

每条解码序列从每轮 3 个候选 token 开始，根据每轮接受的候选数做指数平滑，在 2～4 个之间调整。平滑后的估计达到 2.5 个，或连续两轮各有至少 3 个候选且全部通过时，可扩展到 7 个。剩余预算还会限制候选数。CUDA 12.8 及以上版本先在最近 32K 个 token 中查找与当前末尾完全相同的 24 个 token，命中时尝试沿用其后文，否则由 MTP 层提议。两种提案都由主模型逐个核对，服务只发送已确认的结果。

在 3.0 bpw 零卸载配置下，省略 `--num-draft-tokens` 且当前批次为单路（`B == 1`）时，GPU 会在每轮结束后检查下一轮能否继续复用历史。若找到匹配，下一轮可以一次验证 **31 个历史候选**，另有 1 个主模型输出。要求 CUDA 12.8+、支持相应张量核心内核的 GPU、`--ngram-size` 至少为 24，且批次、生成长度、上下文和 KV 都能容纳 32 个 token。启动日志中 `wide_suffix=auto` 表示由后端按这些条件选择。指定 `--num-draft-tokens` 即可关闭此扩展，即使同时指定 `--dynamic-draft` 也会遵守给出的上限。

携带结构化输出约束（`response_format` / 强制 `tool_choice`）或预算不足时自动走普通解码（保持 1-step CPU/GPU overlap）。省略 `--draft-model mtp` 即关闭投机解码，CLI 不接受该选项。

要固定每轮草稿数，在 `--draft-model mtp` 后加 `--num-draft-tokens 4`。可选 1～7，另有 1 个主模型输出，所以固定 4 个草稿时 `--max-batched-tokens` 至少为 5。加上 `--dynamic-draft` 则把指定数量作为动态上限。两种设置都会根据剩余生成长度、上下文和可用 KV 页缩短最后几轮。

加上 `--record-draft-stats` 后，`GET /health` 增加 `mtp_stats`，从本次启动开始累计验证轮数 `rounds`、实际提议数 `drafted_tokens`、主模型接受数 `accepted_tokens` 和最大单轮草稿数 `max_drafts_seen`。计数涵盖 MTP 和历史匹配的候选，不含主模型额外输出的 token。验收率为接受数除以提议数。遇到结束符或客户端断开时，已完成的验证仍计入统计。

以下参数只控制 `--draft-model mtp` 如何选候选。调整时可同时观察验收率和端到端耗时。

| 参数 | 默认行为 | 可用范围 |
| --- | --- | --- |
| `--ngram-size` | CUDA 12.8+ 匹配 24 个 token，旧版本跳过查找 | 1～128，设为 0 关闭历史匹配。不会关闭模型本身的 Engram |
| `--ngram-window` | 在距离当前末尾最多 32,768 个 token 内查找匹配的末尾位置 | 正整数，最大 2,147,483,647。关闭匹配时省略 |
| `--mtp-vocab-blocks` | 兼容的 6-bit mul1 输出层每轮选 192 个词表块，每块 128 个 token。首轮优先选择提示词用到的块，之后结合主模型验收分数更新 | 这两份 35B 权重可选 1～1,939，设为 0 始终使用完整词表 |

主模型始终对完整词表做精确验收（`T = 0` 贪心或 `T > 0` 无损拒绝/残差重采样）。若要单测 MTP 层本身，可指定 `--ngram-size 0 --mtp-vocab-blocks 0`。显式开启历史匹配需要用 CUDA Toolkit 12.8 或更新版本构建。

### 生成参数

服务和 CLI 都可在启动时设置以下参数。服务端按字段读取请求，省略或传 `null` 时沿用启动值。聊天或续写请求同时传入 `max_completion_tokens` 和 `max_tokens` 时，优先采用前者。参数值仍受上下文和 KV 容量限制。

| 启动参数 | HTTP 字段 | 默认值与含义 |
| --- | --- | --- |
| `--temperature` | `temperature` | 服务为 1，CLI 为 0。取值 0～2，0 使用贪心解码 |
| `--top-p` | `top_p` | 默认 1，须大于 0 且不超过 1 |
| `--top-k` | `top_k` | 默认 0，即不限制候选数量 |
| `--presence-penalty` | `presence_penalty` | 默认 0，取值 -2～2，对已生成 token 施加存在惩罚 |
| `--frequency-penalty` | `frequency_penalty` | 默认 0，取值 -2～2，按生成频次施加线性惩罚 |
| `--repetition-penalty` | `repetition_penalty` | 默认 1，任意有限正数（`> 0`），对提示词与已生成 token 缩放 logits |
| `--seed` | `seed` | 默认 0，随机初始化。需要复现时显式指定非零种子 |
| `--max-tokens` | `max_tokens`、`max_completion_tokens` | 聊天默认 512，续写 256，CLI 128 |

双模型示例将服务温度设为 0。转写后润色若需要采样，可单独在聊天请求中传 `"temperature": 0.7, "top_p": 0.9`，同样支持 GPU 无损投机解码。

### 多轮对话与前缀缓存

服务默认启用统一 Radix Tree 状态缓存（文本与多模态内容指纹统一编址）及 GPU L1 + Host Pinned L2 分级缓存池，客户端照常发送完整历史：

- **Exact-End + CoW 跨会话复用**：请求完成时自动提交精确末尾 KV 与混合模型递推 Checkpoint（GDN / PLE / MTP carry），支持多会话 A → B → A 切换与多轮追问，并在响应 `usage.prompt_tokens_details.cached_tokens` 中报告命中 token 数。
- **Host Pinned L2 池（`--host-cache-tokens`）**：默认 `4M`（支持 `0` 关闭及 `K`/`M` 后缀，按需懒分配，空闲 0 字节驻留）。GPU KV 页满时自动将冷前缀异步下沉至主机页锁定内存，命中时校验完整性并回载。
- **多模态前缀跳过**：多轮图文对话命中前缀时，自动跳过已缓存历史图片的 nvJPEG 与 ViT 编码并保持 MRoPE 位置偏移一致；未命中前缀但图像内容相同时复用共享图像特征缓存。

要测完整预填时间或避免跨请求共享前缀，请使用 `--no-prefix-caching`。参见[多轮实测](benchmarks/README.md#多轮前缀复用)。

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

CLI 和服务端默认使用 `--kv-cache-dtype fp16`。Qwen4 的 256 维注意力头可选 `--kv-cache-dtype int4`，主模型和 MTP 共用这一设置。每 32 个元素经 H32 Walsh-Hadamard 旋转后存一组 FP16 缩放与对称中点 4-bit 量化码，单个 K 或 V 向量由 512 字节减到 144 字节。QSA 索引保持 FP16。量化可能改变生成内容，分块和混合批次也会影响浮点舍入。

下面的配置给 35B 文本推理分配 262,144 个 token 的全 GPU 共享池。10 层 K/V 共占 1,440 MiB，QSA 每 4 个 token 保留一个池化键，共占 160 MiB。开启 MTP 后，还需为草稿层分配 160 MiB。各序列只保留用于跨块计算和回滚的短历史。模型权重、临时工作区和其他状态另计。单个长请求可能占满池，第二条请求需等待空闲块。

```sh
build/perfuse-server --model "$MODEL" --concurrent=1 --kv-cache-dtype int4 \
  --max-seq-len 262144 --max-batched-tokens 256
```

**单序列 1M 上下文（GPU 自主两级分层 KV）**。当 Qwen4 开启 `--kv-cache-dtype int4` 且共享池超过 `16,384` 块（如 `--max-seq-len 1048576`，65,536 虚拟块）时，服务与 CLI（CLI 自动按 2,048 token 有界分块预填）默认自动启用两级分层 KV 缓存（也可通过 `--gpu-kv-blocks` 显式配置：`0` 为自动——`<=16384` 块全驻留 GPU，超过则分配 `4096` 个 GPU 热块 = 64K 热 tokens；设为 `>= 1024` 可自定义热块数，设为等于 `num_kv_blocks` 则强制全 GPU）。全量 H32 INT4 KV 驻留页锁定主机内存（1M 10L+MTP 共约 `6.19 GiB` Host RAM，启动前自动检查可用内存并快失败），QSA 索引全驻留 GPU（`704 MiB`），每层按 GPU 端 Clock-LRU 零 CPU 同步合并换入热块、冷块透明回退 Mapped Host 读取。在 24 GiB RTX 4090 上与 3.0 bpw 零卸载 + MTP + 原图 Vision + Cohere ASR 全同驻时，1M 仅占约 `1,110 MiB` KV+QSA 显存（比 256K 全 GPU 反省 ~500 MiB，加载后仍余 ~`2.8 GiB` 显存）。

```sh
build/perfuse-server --model "$MODEL" --concurrent=1 --kv-cache-dtype int4 \
  --max-seq-len 1048576 --max-batched-tokens 2048 --draft-model mtp --offload-mib 0
```

可用 `cmake --build pkg/backend_cuda/csrc/build --target check_qwen4_kv` 构建数值测试，再运行 `pkg/backend_cuda/csrc/build/test_cuda_qwen4_kv`。测试涵盖量化、MTP 回填、分页注意力、256K 与 1M 分层两级热槽的 CUDA Graph 重放、CoW/Strata 失效及超容量淘汰。

### 35B 权重卸载（实验性，后续单列专项优化）

当前主力验收固定使用 3.0 bpw 零卸载（`--offload-mib 0`）。`--offload-mib` 仍保留作为实验性显存节省选项，按输入词嵌入 → 视觉层 → MoE 专家顺序卸载至页锁定主机内存，计算留在 GPU。量化 Engram 使用独立的主机文件映射，与该开关无关。CLI 和服务端在模型加载完成后会将 CUDA 报告的可用/总显存（`free_mib` / `total_mib`）写到标准错误。

### 图像输入（JPEG / PNG / WebP）

35B 服务端通过 `--vision` 加载视觉编码器。该选项要求构建时启用 nvJPEG（同时链接 `libpng` 与 `libwebp`），在 4K 上下文下实测增加约 950 MiB 常驻显存。CLI 传入 `--image` 时自动启用。4B 仍默认加载可用的视觉编码器。带图请求预填完成后进入纯文本解码阶段同样支持 MTP 投机解码。

支持基线/渐进式 JPEG、PNG（灰度/调色板/RGB/RGBA）与 WebP（有损/无损）。服务端接受 `data:image/{jpeg,jpg,png,webp};base64,...` 或 `--image-dir` 目录下的单个文件名。多张图片按消息内容中的顺序传入。把 `IMAGE_DIR` 指向含有 `photo.jpg` 的目录，再分别运行服务端和客户端命令。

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

默认关闭思考。可用 `reasoning_effort` 选择 `off`、`low`、`high` 或 `xhigh`。支持增量流式 `tool_calls`、强制工具调用（`tool_choice: "required"` 或指定函数）与结构化输出（`response_format: json_object | json_schema`）。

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
