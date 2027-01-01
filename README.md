# Perfuse

Perfuse 是面向单卡本地部署的 OpenAI 兼容推理服务。控制面由 Blood 编写，负责 HTTP 服务、分词、连续批处理调度和资源生命周期管理；原生 CUDA 后端负责模型推理、采样、投机解码与 KV 缓存。

## 核心特性

- **单一可执行文件**：`perfuse` 提供完整的 OpenAI 兼容 API（`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/audio/transcriptions`、`/v1/realtime?intent=transcription`、`/v1/models`、`/health`）。
- **已验证模型**：RTX 4090 上验证了 **Qwen4-35B-A3B**（推荐 EXL3-v3 3.0 bpw 零卸载，支持量化 Engram 与原图视觉）和 **Qwen3-VL-4B**（BF16 / 在线 FP8 / EXL3），RTX 5070 Ti 上验证了 **Qwen4-35B-A3B** 的 [FITQ 2.0](#qwen4-fitq-20) 1.75 和 2.75 bpw 快照。支持同进程加载 **Cohere Transcribe 2.0 Q5_K** 或 **X-ASR-zh-en** 语音转写。
- **无损投机解码**：Qwen4 默认使用内置 **MTP**（`--mtp auto`），可选 **DFlash2** 块扩散草稿模型（`--draft`），均支持贪心与随机采样的无损验收、历史匹配、CUDA Graph 和多路并发。
- **统一 KV 池与 1M 上下文**：单参数 `--kv-cache-tokens` 统一管理 GPU 活跃池与 Host Pinned L2 前缀缓存；配合 Qwen4 INT4 KV 可在单张 24 GiB 显卡上支持单序列 1M 上下文及跨会话多模态前缀复用。
- **自动弹性并发**：默认 `--concurrent auto`，根据可用显存与 KV 池容量动态接纳并发请求，空闲或执行视觉编码前自动回收工作池显存。

## 快速开始

### 预编译包

[GitHub Releases](https://github.com/ghoulr/perfuse/releases) 按 GPU 架构提供 Linux x86_64 压缩包和 `SHA256SUMS`。选择 RTX 40 系列的 `sm89`、RTX 50 系列的 `sm120` 或 Radeon 8060S 的 `gfx1151`。解压后用包内的 `./perfuse` 替换下文的 `build/perfuse`。模型权重需单独准备。

NVIDIA 包使用 CUDA 12.8 运行库和 13.2 汇编器，需要兼容 CUDA 13.2 的驱动。AMD 包需要系统的 libstdc++（GLIBCXX 3.4.30）、ROCm 7.1 运行库和匹配的 hipBLASLt 算子数据。构建环境为 Ubuntu 22.04。

只有推送新版本标签（例如 `v0.6.0`）才会构建并发布这三个包。PR、分支推送和预发布标签（例如 `v0.6.0-rc.1`）均不触发发布。

### 构建

环境要求：Linux、Blood 0.0.28、CMake 3.20+、支持 CUDA 的 Clang、CUDA Toolkit 与 cuBLASLt（默认编译目标 `sm_89`）。设置 `CUDA_ROOT` 指向 CUDA 安装目录；如需图像输入，另确保 `NVJPEG_ROOT`（默认跟随 `CUDA_ROOT`）及 `libpng`/`libwebp` 可用，否则构建纯文本后端。

```sh
cmake -S pkg/backend_cuda/csrc -B pkg/backend_cuda/csrc/build \
  -DCUDA_ROOT="$CUDA_ROOT" -DNVJPEG_ROOT="${NVJPEG_ROOT:-$CUDA_ROOT}"
cmake --build pkg/backend_cuda/csrc/build
mkdir -p build
blood check && blood lint && blood test
blood build server.main -o build/perfuse --release
export LD_LIBRARY_PATH="$PWD/pkg/backend_cuda/csrc/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

在 AMD Radeon 8060S（`gfx1151`）上，安装 ROCm 的 `hipcc`、HIP 和 hipBLASLt 后，将上面的 CMake 配置命令换成 `cmake -S pkg/backend_cuda/csrc -B pkg/backend_cuda/csrc/build -DPERFUSE_ROCM=ON -DROCM_ARCH=gfx1151`。其余构建步骤相同。

### 启动服务

将 `MODEL` 设为完整的本地模型快照目录。Qwen4 35B 支持 EXL3 和 [FITQ 2.0](#qwen4-fitq-20)。Qwen4 EXL3 快照需带独立的 `ngram_embedding.safetensors`，主力验收配置为 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw` 零卸载（`--offload 0`）。


最简启动：

```sh
build/perfuse serve --port 8000 --model "qwen4-35b-a3b=$MODEL"
```

**Ryzen AI Max+ 395 / Radeon 8060S** 使用 [Mia Qwen4-35B-A3B EXL3 v3 4.0 bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB)。快照名为 `24GB`，包含三个主分片和独立的 Engram 表。以下配置用于[单路聊天基准](benchmarks/README.md#35b-单路聊天)，日常使用可去掉 `--no-prefix-caching`。

```sh
build/perfuse serve --port 8000 --concurrent 4 --model "qwen4-35b-a3b=$MODEL" \
  --kv-cache-tokens 32K --kv-cache-dtype fp16 --max-batched-tokens 2048 \
  --mtp auto --offload 0 --no-prefix-caching
```

**GLM-5.3-Flash（Radeon 8060S，128 GiB 统一内存）** 支持 [Mia EXL3 2.5 bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw) 文本聊天和自动工具调用。使用完整快照，加载时跳过视觉权重。实测 BIOS 分配 96 GiB 显存，另外约 14.77 GiB 系统内存用于映射 7 层路由专家。全部专家常驻内存，GPU 直接读取，无需逐 token 从磁盘调入。

```sh
build/perfuse serve --model "glm-5.3-flash=$MODEL" --draft "$NEXTN_DIR"
```

GLM 默认最多 4 路，共享 256K（262,144）token 预算，单路可用全部预算，输入和输出合计计入预算。默认 FP8 MTP 已通过单路 262,030 token 输入的口令检索。MLA 按需分配 FP16 缓存，KDA 按请求保存递归状态，禁用跨请求前缀复用。请求中可用 `chat_template_kwargs.enable_thinking=false` 关闭思考。

Mia 快照不含 MTP。要启用官方 MTP，`$NEXTN_DIR` 只需包含[智谱 BF16 NextN 层](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/f9fed3bbc82291073373d67452e9f25317ef7577)的 889 个张量，保留第 45 层原名，按不超过 512 MiB 的 safetensors 分片和 `model.safetensors.index.json` 组织。加载时默认将 NextN 专家转为 FP8，无需校准集。单路贪心时自动选择 1–3 个草稿。可在 `--draft "$NEXTN_DIR"` 后追加 `--mtp 1`、`--mtp 2` 或 `--mtp 3` 固定宽度。`--mtp 0` 会关闭 NextN，即使 YAML 已指定草稿目录也不会加载它。需要保留 BF16 专家时，在启动命令前加 `PERFUSE_GLM5_MTP_FP8=0`。启动日志中的 `fp8` 指主模型，和草稿专家精度独立。

省略 `--draft` 可只加载 Mia 主模型。也可用 `--draft ngram` 从已出现的文本中预测后续 token。[性能和上下文测试](benchmarks/README.md#glm-53-flash-在-radeon-8060s-上的表现)中 512K 的口令检索使用 ngram。

**24 GiB 单卡推荐配置（RTX 4090）**。35B 零卸载，自适应 MTP，4M 统一 KV 池，128K GPU 热槽，支持单序列 1M 上下文和原图视觉。服务默认不加载 ASR。需要语音时可按[语音转写](#语音转写)单独启用。

```sh
build/perfuse serve --port 8000 --model "qwen4-35b-a3b=$MODEL" \
  --mtp auto \
  --kv-cache-dtype int4 --kv-cache-tokens 4M --gpu-kv-tokens 128K \
  --offload 0 --vision
```

运行 `build/perfuse --help` 可查看完整参数与默认值。服务启动时会在 stderr 打印实际规划的上下文上限、KV 池分配、投机模式和可用显存（`free_mib`）。

### 部署配置

`serve` 和 `check` 共用配置。监听地址、端口、并发和队列放在第一个 `--model` 前。每个 `--model ID=PATH` 开启独立作用域，省略 `ID=` 时使用路径末段。路径指向本地文件或目录，相对路径按进程工作目录解析。模型 ID 保留大小写，允许用 `/` 分段，每段以 ASCII 字母、数字或下划线开头，后续还可使用点和连字符。LoRA 名只允许一段，请求使用 `底座ID:适配器名`。

以下配置可保存为 `perfuse.yaml`。替换本地路径后启动。四种任务均可单独运行或任意组合，每种任务最多一个模型。服务只注册已配置任务的路由，始终提供 `/health` 和 `/v1/models`。只有启用生成时才接受 `--concurrent` 和 `--max-queue`。

```yaml
server:
  host: 127.0.0.1
  port: 8000
  concurrent: 12
  max-queue: 64
models:
  Qwen/Qwen3-VL-4B-Instruct:
    path: /models/Qwen3-VL-4B-Instruct
    precision: fp8
    context: 8K
    draft: /models/draft
    lora:
      OCR: /models/ocr
      Marks: /models/marks
  Qwen/Qwen3-VL-Embedding-2B:
    path: /models/embedding
    task: embed
    context: 4K
  File:
    path: /models/cohere.gguf
    task: transcribe
  Live:
    path: /models/xasr-160-fp16
    task: realtime
    device: cpu
    final: File
```

```sh
build/perfuse check --config perfuse.yaml
build/perfuse serve --config perfuse.yaml --port 9000 --model Qwen/Qwen3-VL-4B-Instruct --context 16K
```

`--config` 紧跟子命令。加载 YAML 后，`--model ID` 只选择已声明的模型，显式命令行字段覆盖对应配置。重复字段、未知名称、错误作用域或无效定稿引用会报错。布尔值在 YAML 中使用 `true` 或 `false`，命令行使用 `--vision`、`--no-vision` 等开关。默认任务为 `generate`。配置没有版本字段。`check` 只校验配置和引用，实际权重、设备及可用显存由 `serve` 加载时检查。

从 0.5.x 迁移时，在可执行文件后加 `serve`，把 `--model-id` 合入 `--model ID=PATH`。将 `--runner pooling` 改为 `--task embed`，`--fp8` 改为 `--precision fp8`，每个适配器单独使用一次 `--lora`。将旧的上下文、草稿和卸载参数分别改为 `--context`、`--draft`、`--offload`。移除服务端采样选项。客户端通过 `GET /v1/models` 获取实际发布的名称。

### 验证请求

服务默认仅监听 `127.0.0.1:8000`（可用 `--host 0.0.0.0` 对外监听，`--model ID=PATH` 自定义模型名）：

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"法国的首都是哪里？"}],"temperature":0,"max_tokens":32,"stream":true}'
```

## 核心功能与配置

### Qwen3-VL 的 LoRA 与向量服务

生成服务通过 `--model` 选择底座。按需添加静态 LoRA、一个草稿目录和一个独立的向量模型。每个 LoRA 目录需包含 `adapter_config.json` 和 `adapter_model.safetensors`。

```sh
build/perfuse serve --concurrent 8 --model "base=$QWEN3_VL_4B" --vision \
  --lora detect="$RELEASE/detect" --lora ocr="$RELEASE/ocr" --lora marks="$RELEASE/marks" \
  --image-min-pixels 1024 --kv-cache-tokens 32K --context 6144 \
  --max-batched-tokens 4096
```

`GET /v1/models` 返回底座和已注册的完整名称。`/v1/completions` 与 `/v1/chat/completions` 均通过 `model` 选取完整名称，流式和非流式响应都回显该名称。使用 `"model":"base"` 可直接请求底座。未知名称返回 404。变更注册表需重启服务。

```sh
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"base:ocr","prompt":"Hello","temperature":0,"max_tokens":16}'
```

各适配器共享语言底座，允许在同一批次中使用不同的秩。视觉编码器在启动时仅合并有增量的投影。关闭视觉后仅加载语言侧增量，纯视觉适配器会报错。KV 前缀、图像特征及在途编码按适配器隔离。当前支持标准 LoRA 的 A/B 权重和全局 `lora_alpha/r` 缩放，不支持 DoRA、逐层秩或缩放覆盖、预量化底座、权重卸载和 n-gram 投机解码。

Qwen3-VL 可在上面的启动命令加 `--draft "$RELEASE/draft"`，让底座和三个适配器共享一份 EAGLE3 草稿。请求仍只指定 `model`，由该请求选中的底座或 LoRA 验证草稿。请使用与目标模型匹配的草稿目录，包含 `config.json`、`model.safetensors` 和权重内的 `d2t` 词表映射。

生成服务默认使用 BF16。在支持 FP8 的 GPU 上，可加 `--precision fp8` 对语言底座在线量化，视觉编码器及 LoRA 因子仍用 BF16。4B 使用逐行激活缩放，固定投影和注意力归约顺序。后端按实际维度和页大小声明能否复用前缀，容量规划和调度共用这份声明。量化可能改变生成结果，请用目标数据和并发度对照 BF16 验证业务精度。语言侧在投影结果上叠加增量，与提前把 LoRA 合入 BF16 权重的舍入顺序不同。

上例面向 24 GiB 的 RTX 4090。Web 小图 OCR 使用 `--image-min-pixels 1024`，默认下限为 65536 像素。图像网格仍按 32 像素对齐。对比冷、热推理时，启动日志中的 `prefix_caching`、`vision_caching` 和 `host_l2_tokens` 给出实际生效的配置。需要每次都重新编码图片和预填输入时，同时指定 `--no-vision-caching --no-prefix-caching`。

#### 同端口提供图文向量

在生成命令上添加 `--model NAME=DIR --task embed` 即可启用 `POST /v1/embeddings`。向量名称会出现在 `GET /v1/models`，必须与生成底座、LoRA 和语音模型的名称区分开。向量请求和生成请求共用 `--max-queue`，容量用尽时返回 429。未配置向量模型时不会为它分配显存。

```sh
build/perfuse serve --concurrent 12 --model "base=$QWEN3_VL_4B" --vision --precision fp8 \
  --lora detect="$RELEASE/detect" --lora ocr="$RELEASE/ocr" --lora marks="$RELEASE/marks" \
  --draft "$RELEASE/draft" \
  --context 8192 --kv-cache-tokens 24K --max-batched-tokens 4096 \
  --model "qwen2b-embedding=$QWEN3_VL_EMBEDDING_2B" --task embed

curl -fsS http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2b-embedding","input":["示例一","示例二"],"dimensions":512}'
```

Qwen3-VL-Embedding-2B 使用独立的 BF16 权重、分词器和默认 4096 token 的临时 KV。生成侧的 FP8、草稿、LoRA 和前缀缓存只作用于生成底座。每轮调度最多取一批向量，按并发上限和 token 预算切分长数组，按输入顺序返回。只有向量需求时也可单独运行 `build/perfuse serve --model "qwen2b-embedding=$QWEN3_VL_EMBEDDING_2B" --task embed`。

- OpenAI 格式的 `input` 支持字符串、字符串数组、token ID 数组和多组 ID。ID 直接送入模型，调用方负责模板与末尾的池化 token。越界 ID 和裸媒体占位符会被拒绝。
- vLLM 风格的图文输入可用 `input` 或 `messages` 传一组消息或多组独立消息，两字段互斥。单批最多 2048 项，图片总量最多 16 MiB。省略系统消息时使用 `Represent the user's input.`。`add_generation_prompt` 默认开启，关闭后仍会添加池化 token。
- `dimensions` 可选 2048（默认）或 512。`encoding_format` 可选 `float`（默认）或 `base64`（小端 float32）。GPU 在最后一个 token 的隐状态上做归一化，跳过词表投影和采样。512 维结果取前 512 个分量，归一化后经 FP16 舍入再归一化。

模型能力声明、KV 存储约束和调度契约的检查方式见[新模型接入契约](pkg/core/README.md)。

### Qwen4 FITQ 2.0

将 `MODEL` 指向 Morrowmake 发布的 [2.75 bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw) 或 [1.75 bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw) 完整快照。Perfuse 通过 `config.json` 的 `quantization_config` 自动识别格式。缺少 `tokenizer.json` 时，内置分词器会读取快照自带的 `tiktoken.model` 和 `tokenizer_config.json`，无需执行模型目录中的 Python 代码。

```sh
build/perfuse serve --concurrent 2 --model "qwen4-35b-a3b=$MODEL" --no-vision \
  --kv-cache-dtype int4 --kv-cache-tokens 8K --max-batched-tokens 256 --mtp 0
```

Perfuse 自动采用这两份快照的采样配置（`temperature=1.0`、`top_k=20`、`top_p=0.95`）。实测 1.75 bpw 在 `top_k=0`、`top_p=1.0` 时，长回答可能逐渐混入无关的多语言片段。若出现这种情况，请检查启动日志和客户端是否覆盖了[默认生成参数](#默认生成参数)。

在 RTX 5070 Ti 上按上述配置启动，1.75 和 2.75 bpw 快照加载后的整卡显存占用分别约为 8.7 和 12.9 GiB。将 `--mtp 0` 替换为 `--mtp 3` 或 `--draft "$DFLASH2_MODEL"` 启用投机解码。两种方式均可把 `--no-vision` 换成 `--vision --image-max-pixels 262144`。在 16 GiB 显卡上同时启用 2.75 bpw、视觉和投机解码时，实测处理请求后仅剩约 0.4 GiB 显存，提高图片分辨率或并发数前请检查余量。

2.75 bpw 快照有 17 个分片，约 50.9 GiB。1.75 bpw 快照有 16 个分片，约 46.9 GiB。两者均包含约 38.2 GiB 的原始 BF16 Engram 表，通过主机文件映射按需读取行，建议放在本地 SSD。

注意力、共享与路由专家和输出头在显存中保持压缩，CUDA 内核直接解码，激活按 128 个值一组动态量化。小批次融合专家投影与激活，长输入按专家分组执行。`int8row` 词嵌入在 GPU 上按 token 解码。HC 混合器、PLE 投影和启用的视觉层在加载时由 GPU 还原。复测方法见 [FITQ 与 EXL3 同卡对照](benchmarks/README.md#qwen4-的-fitq-与-exl3-同卡对照)。

加载时会检查 `fitq_manifest.json` 的签名和逻辑权重摘要、`model.safetensors.index.json` 和所有分片头，并对需要上传权重的分片逐文件校验 SHA-256。若要连同按需映射的表和未启用的分片一起校验，可先用上游工具执行 `fitq verify "$MODEL"`。

支持 [FITQ 2.0 规范](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md) 中的 `2.0` 和 `2.0-dev` Qwen4-35B-A3B 完整快照，使用 `input_major` 排列、15 种 `fq0p5` 至 `fq6` 码本、`plain8`、`int8row` 词嵌入和原始 BF16 Engram。旧版 `.fitq`、`packedrow` 表、部分层快照、正值 `--offload`、`--precision fp8` 和 `--int8-prefill` 不受支持。

格式与数值测试参考 [FITQ by Morrowmake](https://github.com/Morrowmake/fitq)（Copyright 2026 Morrowmake，参考实现 Apache-2.0，规范与测试向量 CC BY 4.0）。

### 投机解码

Qwen4 支持两种无损投机解码方案（互斥，不可同时传入），`GET /health` 会实时返回验收统计：

- **内置 MTP（默认）**。省略投机参数时自动使用模型内置的 MTP 权重，等价于 `--mtp auto`。引擎根据接受率选择 2～7 步，再按批量和可用预算缩短，16 路同时投机时每路生成 1 个草稿 token。用 `--mtp N` 指定 1～7 步，或用 `--mtp 0` 关闭。若 Qwen4 快照不含 MTP 权重，请显式关闭或指定外部草稿模型。
- **DFlash2（可选）**。单独传入 `--draft DIR` 指向本地 DFlash2 权重目录（如 `incoai/Qwen4-35B-A3B-DFlash2`）。加载时自动跳过内置的 `mtp.*` 权重，使用外部模型并行生成草稿。

两种 Qwen4 方案均支持：
- 贪心（`temperature: 0`）与随机采样（`temperature > 0`）的 GPU 端无损验收；
- 单路历史片段匹配（支持单轮最多 31 个历史候选）与 CUDA Graph 加速；
- 多路并发、前缀缓存以及带图请求在预填完成后的纯文本解码阶段。

Qwen3-VL 的投机解码需要 CUDA 12.8+ 和 128 维注意力头。使用 `--draft DIR` 加载 EAGLE3 时，BF16 和在线 FP8 底座支持多 LoRA，最多 32 路；EXL3 最多 8 路，不支持 LoRA。`--draft ngram` 仅支持未注册 LoRA 的单路 BF16 或 EXL3。

在 BF16 或在线 FP8 上，EAGLE3 通过通用调度器验证带文法、惩罚或随机采样的请求。显式验证每路支持 1～3 个候选。旧草稿在第二、三位命中偏低时，可搭配 `--draft` 传入 `--max-draft-tokens 2`，保留自适应调度并限制显式验证宽度。动态调度按 32 个验证行分配预算，超过 10 路时每路仍可验证 1 个候选。剩余生成长度或可用 KV 不足时，调度器会单独缩短该路的草稿。换批时按请求保留最近 256 行草稿 KV 和尚未投影的已确认特征。

目标模型按原请求的 LoRA、惩罚历史和文法状态逐位置采样。每路只提交连续匹配的候选和紧随其后的一个目标采样，遇到 EOS 即结束。连续的无约束贪心批次可在普通步内验证多分支草稿。两条路径均计入 `/health` 的 `mtp_stats`，按每路实际执行的验证计数，已经验收并排队的 token 出队时不重复统计。EXL3 的 EAGLE3 与 n-gram 目前只支持连续、无惩罚、无文法掩码的贪心验证。

Qwen3-VL 的 BF16 / FP8 EAGLE3 和 Qwen4 的 MTP、DFlash2 均支持 `response_format`、强制 `tool_choice`，也允许有约束与无约束的请求混批。引擎沿草稿逐位置生成文法掩码，约束主模型的验收分布。单路遇到唯一合法的完整草稿时可以跳过草稿模型。带约束请求不使用 31 个 token 的历史长草稿。投机轮只选择已就绪且有足够生成余量和 KV 空间的序列。等图、客户端背压或对齐检查点的序列可以暂时留在批外。普通步和投机轮仍然共用主模型，切换前先收取在途结果。

### 统一 KV 缓存池与 1M 上下文

KV 缓存与前缀复用由一组统一参数控制（均支持 `K`/`M` 后缀，内部按 16-token 页对齐）：

| 参数 | 说明 |
| --- | --- |
| `--kv-cache-tokens SIZE` | 服务总 KV 缓存容量（GPU 热池 + Host Pinned L2 LRU），默认 `max(8K, max-seq-len)` |
| `--gpu-kv-tokens SIZE` | 可选 GPU 热槽预算；默认 `auto`（总池 `<= 256K` 全驻留 GPU，超过则默认 `64K`） |
| `--context SIZE` | 单请求最大上下文长度；默认按模型上限与 KV 池自动推导（未设池时为 `4096`） |
| `--kv-cache-dtype fp16\|int4` | 默认 `fp16`。Qwen3 的 128 维 KV 头与 Qwen4 的 256 维 KV 头可选 `int4` |
| `--active-kv-tokens SIZE` | 活跃池容量。使用分层 INT4 时可大于 GPU 热池，GPU 至少保留 16K token |
| `--no-prefix-caching` | 关闭跨请求 KV 前缀复用，保留请求内分页 KV |
| `--no-vision-caching` | 关闭图像特征缓存和在途编码合并，不影响已命中的 KV |

**前缀复用**：默认开启统一 Radix Tree 状态缓存。多轮对话或跨会话切换时，客户端照常发送完整历史即可自动命中精确末尾 KV 与循环状态（响应 `usage.prompt_tokens_details.cached_tokens` 报告命中数）；命中的历史图片会跳过解码与 ViT 编码。超出活跃池的 KV 容量会自动作为 Host Pinned L2 冷缓存按需分配。

Qwen3-VL-4B 的 INT4 KV 每个 K 或 V 头占 72 字节。36 层、8 个 KV 头合计每 token 41,472 字节。例子 `--kv-cache-dtype int4 --kv-cache-tokens 24K --active-kv-tokens 20K --gpu-kv-tokens 16K --context 18K` 支持活跃请求超出 GPU 热池，另留 4K 作为冷前缀。长上下文访问主机页会消耗 PCIe 带宽。

Qwen4 首轮和续聊都会保留系统和工具定义的缓存边界，在最新输入结束、生成提示开始前按页保存循环状态。对齐点落在最后一张图片内部时，检查点移至图片末尾，避免为每条历史回复拆开预填。调度器用预填耗时和循环状态大小估算重算与保存的成本，跳过离已有检查点、下一处提示边界或输入末尾过近的可选检查点。明确的共享分叉仍优先保存。

对于带循环状态的模型，只有从同一检查点恢复的页面才能共享。即使输入相同，不同批次重新计算的 KV 也可能有数值差异。缓存会沿检查点所属的路径核对文本和图片，未能确认匹配的部分会重新计算。并发请求重复发布相同检查点时，先发布的副本继续有效，另一请求沿用自己计算的页面。

主机检查点池满时，活跃引用受到保护，优先淘汰已被后续状态取代的冷检查点，优先保留仍有请求等待的检查点。同级按闲置时间与重算 token 数之比淘汰，越久未用、重算越少的越先淘汰。历史命中次数不再作为评分倍数。

Qwen4 的 GPU 检查点池按需分配。基础上限为 4 份。有主机缓存且服务并发上限超过 4 路时，可按并发上限增加共享槽位，增量受主机检查点容量限制。默认 16 路最多 20 份。新保存的状态会在请求已复用至少 64 个 token、检查点位置达到单步预填上限，或同一步待提交的检查点占满现有槽位时尝试扩容。从主机回载已有状态时也可以扩容。

扩容前先为满并发工作池和视觉编码预留显存。余量不足或读不到显存信息时，复用已有缓冲。换出时，优先保留还没被复用且有请求等待的检查点，其次是其余新锚点和多次命中的前缀。

图片按完整内容匹配，调度器跳过图片内部的可选检查点。最后一张图后还有文本时，如果预估的重算量超过一次混合调度的预填预算，且足以抵消状态保存和恢复成本，调度器会尝试在图末精确保存状态。图前内容和图片相同、图后指令变化时，命中该检查点即可跳过视觉编码，即使视觉特征已被淘汰。

**256K 与 1M 上下文示例**：

```sh
# 256K 全 GPU 共享池（Qwen4 INT4 KV，约 1.6 GiB 显存）
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --kv-cache-dtype int4 --kv-cache-tokens 256K

# 1M 单序列上下文（自动启用 64K GPU 热槽 + Host Pinned 两级分层 KV）
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --kv-cache-dtype int4 --kv-cache-tokens 1M --mtp auto

# 4M 统一池 + 128K GPU 热槽（1M 活跃分层池 + 3M Host L2 前缀缓存）
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --kv-cache-dtype int4 --kv-cache-tokens 4M --gpu-kv-tokens 128K --mtp auto
```

> 启用 1M 分层 KV 时，全量 INT4 KV 驻留主机锁页内存（10 层约 5.6～6.2 GiB RAM，启动前会自动校验可用内存并快失败），QSA 索引常驻 GPU，热块由 GPU 自动按需换入。在 24 GiB 显卡上同时运行 35B + 视觉 + 语音时，建议观察启动日志中的 `free_mib`，显存紧张时可适当降低 `--gpu-kv-tokens` 或设置 `--image-max-pixels 2097152`。

### 并发与可选加速

混合负载中，调度器根据已就绪的输入长度、解码行的历史 KV 总量、近期投机验收收益和耗时选择下一步。普通步先为能继续解码的请求保留位置，再根据 CUDA 事件测得的耗时和上下文长度估算预填预算。默认优先整批完成时间。在没有语音段执行时，调度器会把预算扩到当前可推进的输入量，减少仅因延迟目标而拆开的预填步。待处理输入越多，留给额外投机轮的时间越少。语音段实际执行时，调度器会限制预填预算并暂停主动后台写回。仅加载 ASR 模型不会触发这项限制。`--max-batched-tokens` 仍是硬上限。短文本按扣除可复用前缀后的工作量参与分块，最多占剩余预算的一半。队首请求最多被后来的短请求超越 4 次。

启用视觉后，每个模型有一个独立的 `perfuse-vision` 线程，负责图片解码、提交 ViT 计算和等待 GPU 完成。每次只处理一张新图，特征保留在 GPU 上。调度器先领取已完成的编码，优先满足被图片阻塞的请求，再为可继续处理文本的请求或队首等待者提前启动编码，并将图前文本推进到尚未就绪的图片边界。循环状态模型会避免为过短的前缀单独切块。等待首张图片的请求无需预先分配整段 KV。启用图像特征缓存时，同一缓存键的在途编码可供其他请求等待复用。显存估算包含新增视觉工作区。空间紧张时先释放闲置特征，再按实际缺口回收检查点缓冲区或将检查点移出 GPU。若首字变快但长回复完成变慢，可固定客户端负载，用 `--concurrent 8` 与自动并发对照。Qwen4 的批量投机 CUDA Graph 支持最多 8 路，MTP 在各路草稿等宽、总验收行数不超过 32 时可覆盖至多 16 路。超出图的适用范围时仍可执行投机验收。

设置 `PERFUSE_TRACE_TIMING=1` 可在标准错误中查看调度选择、普通步统计和请求耗时。带 `_us` 的耗时单位为微秒，带 `_ns` 的时刻来自主机单调时钟。

- `ingress` 以请求序号关联预处理开始、准备完成和进入引擎的时刻。`submit` 和 `collect` 按普通步提交开始时刻 `id`（纳秒）配对，记录实际成员与领取区间。主机提交耗时可能包含驱动等待，与设备耗时存在重叠。
- `media_mem` 记录准备缓存图像前的显存余量、工作区和特征估算值，单位为字节。`vision` 记录成功编码的图像尺寸、执行路径、排队和工作线程用时。`vision_claim` 按图像 ID 记录领取时刻，可与 `done_ns` 相减。
- `spec` 记录 CUDA 实际参投人数、验证行数、包含额外采样 token 的验证结果数和执行路径。`verified` 中的 `committed` 是引擎推进的生成量，可能含 EOS。`switch` 记录从选择投机到开始本轮之间的耗时，包含领取在途普通步和重新选取成员。CUDA 事件区间可能包含等待其他流、文法处理或主机提交的时间，不可将各段直接相加。
- `plan` 记录决策时可见的工作量、语音活动状态、预算和预计耗时。投机轮的 `elapsed_us` 是本轮墙钟耗时。普通步异步提交，实际 GPU 耗时见 `step`。
- `step` 按逻辑阶段记录解码 token 数 `d` 和预填 token 数 `p`，单 token 预填也计入 `p`。`dkv` 是解码行的历史 KV 长度之和，`pkv` 是按输入 token 数加权的预填历史 KV 平均长度。
- `timing` 按请求记录各阶段耗时。`queue_us` 记录首次接纳前的等待，`vision_us` 包含等待图像编码器空闲和完成的时间，`ttft_us` 从进入引擎算到首个采样结果，`decode_us` 从首个结果算到结束。各阶段可能重叠，客户端观测还包含 HTTP 和输入处理。

- **弹性并发**：默认 `--concurrent auto`，调度器依据显存余量与 KV 池动态调节并发路数，并自动命中分桶解码 CUDA Graph；也可用 `--concurrent N` 显式设硬上限。`--max-queue N` 限制在途总请求数（默认 `64`，超限返回 HTTP 429）。
- **近似 INT8 预填（可选）**：`--int8-prefill`（默认关闭，仅适用于 Qwen4 EXL3，与 `--precision fp8` 互斥）按**本步整批总 token 数**触发：当单步总 token 数 `>= 256`、步内至少有一条序列处于预填（`q_len > 1`）、非投机验收且本步无图像输入时启用 INT8 投影加速（多条较短预填合批累计达到 256 token 也会触发；若将 `--max-batched-tokens` 设低于 256，单条长输入同样不会触发）。可明显降低长输入 TTFT，但会轻微改变预填数值精度，纯解码与投机验收精度不变。
- **权重卸载（实验性）**。默认 `--offload 0`，量化 Engram 仍独立映射到主机内存。Qwen4 EXL3 使用 `--offload auto` 时，加载器根据权重头、KV 池、运行工作区估计值和可用显存决定是否将输入词嵌入映射到主机，视觉与专家仍在 GPU。其他模型使用 `auto` 时保持零卸载。自动估算无法保证任意负载都能装下。指定 `--offload 970MiB` 或 `--offload 4GiB` 可设置卸载目标，此时也可能卸载视觉或专家权重。

### 图像输入

35B 默认按权重配置启用视觉编码器，`--no-vision` 可关闭视觉（约增加 950 MiB 常驻显存，要求构建时启用 nvJPEG）；4B 会自动加载可用的视觉权重。支持基线/渐进式 JPEG、PNG 和 WebP，图片可通过 `data:image/...;base64,...` 内联传入，或通过 `--image-dir` 指定本地白名单目录传文件名：

```sh
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --vision --image-dir "$IMAGE_DIR"

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":[
    {"type":"image_url","image_url":{"url":"photo.jpg"}},
    {"type":"text","text":"请描述这张图片。"}
  ]}],"temperature":0,"max_tokens":64}'
```

显存紧张时可用 `--image-max-pixels 2097152` 限制单张送入视觉编码器的分辨率（默认 `0` 表示沿用模型上限；以 4K 图为例，默认约 8,160 图像 token，设此上限后降至约 1,980 token）。

### 显式缓存断点和预热

同一份图片或文档要回答多个问题时，可以把固定内容放在前面，在最后一个固定内容块上设置 `prompt_cache_breakpoint`。以下请求复用上面的 `--image-dir` 配置，先预热图片，再提问。

```sh
for question in '' '请提取发票金额'; do
  jq -n --arg question "$question" '{
    model: "qwen4-35b-a3b",
    messages: [{role: "user", content: ([
      {type: "image_url", image_url: {url: "photo.jpg"}, prompt_cache_breakpoint: {mode: "explicit"}}
    ] + (if $question == "" then [] else [{type: "text", text: $question}] end))}],
    max_tokens: (if $question == "" then 0 else 64 end)
  }' | curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
done
```

- `/v1/chat/completions` 的 `text` 和 `image_url` 块都可标记。断点覆盖从输入开头到该块末尾的完整前缀，包括模板、工具定义和图片。后续仍传完整输入，保持需要复用的部分一致。用 `usage.prompt_tokens_details.cached_tokens` 查看实际复用量。
- 可以标记多处。调度器优先在下一个标记处保存状态，跳过此前的可选检查点。已有更长命中时直接复用。最后一个标记之后以及未标记的请求沿用自动策略。Qwen3 相邻文本块经过 BPE 合并后，若标记落在单个 token 内部则忽略该标记，保持分词结果不变。
- `/v1/chat/completions` 和 `/v1/completions` 都支持 `max_tokens: 0`。服务端完成输入预填后返回 `finish_reason: "length"` 和 `completion_tokens: 0`，不采样。可以异步发起预热。等预热完成再提问，可避免与尚未完成的计算竞争。预热也消耗计算资源，前文尚未确定时可能产生额外预填。
- 断点不锁定资源。是否保留取决于缓存容量和资源压力，无固定 TTL。关闭前缀缓存时仍执行预填，结果不会跨请求保留。
- 显式断点可能改变预填分块。量化模型即使使用 `temperature: 0`，不同分块下的输出也可能不同。验证缓存恢复的结果时，请在冷启动和预热两组请求中使用相同的断点。

即使图前内容发生变化，同一图片仍可按内容指纹和网格尺寸复用 GPU 视觉特征，语言模型按新上下文重新预填。启动时，服务端为并发工作池和视觉工作区预估余量，再用剩余显存确定图片特征缓存上限。显存信息不可用或余量不足时沿用 512 MiB 上限。特征按需分配，显存紧张时优先回收闲置特征。

### 工具调用与结构化输出

`/v1/chat/completions` 支持：

- **函数工具调用**：传入 `tools` 定义，支持 `tool_choice` 为 `auto`（默认）、`none`、`required` 或指定函数，支持流式增量 `delta.tool_calls` 与多轮工具回传（服务端不执行工具，请在收到 `finish_reason: "tool_calls"` 后执行并追加 `role: "tool"` 消息）。
- **思考控制**：Qwen4 默认关闭思考；可通过 `reasoning_effort`（`off` / `low` / `high` / `xhigh`）或 `chat_template_kwargs.enable_thinking` 控制。Qwen3-VL-4B-Instruct 使用原生模板，不提供独立思考通道。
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

#### JSON Schema 验证与结构化生成

`grammar` 按 [Draft 2020-12](https://json-schema.org/draft/2020-12) 验证完整 JSON。支持布尔 schema、逻辑组合、条件、依赖、`$ref`、`$dynamicRef`、`unevaluatedProperties` 和 `unevaluatedItems`。数值比较与 `multipleOf` 使用精确十进制，`uniqueItems` 按 JSON 值比较，字符串长度按 Unicode 码点计数。省略 `type` 时，关键词只限制适用的值类型。例如只写 `minimum` 仍允许字符串。

```blood
let registry = grammar.SchemaRegistry.parse(r#"{"type":"array","uniqueItems":true}"#)?
assert registry.validate("[1,2]")?
assert !registry.validate("[1,1.0]")?
```

单次验证可用 `grammar.validate_json_schema(schema, instance)`。复用同一 schema 时，`SchemaRegistry.parse` 的第二个参数可传入以 URI 为键、schema 为值的 JSON 对象。引用从注册资源和内置的 Draft 2020-12 元 schema 中解析，不发起网络请求。`registry.annotate(instance)` 返回成功分支的注解及其来源和实例位置。默认将 `format` 作为注解，传入 `registry.validate(instance, .{ assert_formats: true })` 可开启 19 种标准格式的断言。仅在需要兼容旧版 `dependencies` 时启用 `legacy_dependencies`。

`response_format.json_schema.schema` 使用相同的求值器检查静态文法无法表达的约束，沿用生成时的格式断言。服务端支持内置元 schema 和请求中内嵌的资源。能编译的约束会提前过滤 token，涉及完整实例的约束会在候选 token 结束 JSON 或允许 EOS 前检查。复杂组合可能进入没有合法后续的前缀，调用方仍应检查 `finish_reason`。Qwen4 工具调用的 XML 参数继续使用独立的静态文法。

生成时，`json_object` 和 `json_schema` 使用单行 JSON，逗号和冒号后最多允许一个空格。开启思考时，`</think>` 后可出现至多两个换行。静态文法可能限定属性顺序、数值写法和格式的常用形式。完整实例验证不受这些输出样式限制。

[官方测试套件与复现步骤](app/schema_suite/README.md)涵盖验证、可选格式和注解。求值受 Blood JSON 解析深度、递归深度和正则执行预算限制。正则使用 Blood 的 `regex` 包适配 ECMAScript Unicode 语义，部分无界后顾断言仍受底层引擎限制。日期时间的闰秒按 UTC 月末检查。

### 语音转写

只提供文件转写时，直接启动一个 `transcribe` 模型。也可以把同一个模型块添加到其他任务的启动命令中。

```sh
build/perfuse serve --model "cohere-transcribe-2.0=$ASR_GGUF" --task transcribe
```

客户端用相同的模型名上传录音。

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F language=auto -F response_format=json \
  -F "file=@${WAV_FILE};type=audio/wav"
```

- **音频要求**：单声道、16 kHz、16 位 PCM WAV，最短 10 ms（160 采样点），请求体不超过 32 MiB（约 17 分钟）。35 秒（560,000 采样点）及以内直传单段推理；更长录音自动优先在静音处分段并平衡尾段，顺序复用后端资源后合并文本。
- **Cohere 参数**：`language` 默认 `auto`（也支持 `zh`、`en` 等词表语言），`transcript_mode` 支持 `clean`（默认）和 `verbatim`，`response_format` 支持 `json` 和 `text`（暂不使用 `prompt` 词汇偏置）。
- **并发行为**：转写可与聊天/视觉并行执行；同一时刻处理 1 条转写请求，繁忙时返回 HTTP 503。

### 实时转写（WebSocket）

只运行实时转写时，使用已打包的 160 ms CPU 权重即可。此时服务不会加载生成模型、分词器或 KV 缓存，发行包仍需满足对应平台的动态库要求。

```sh
build/perfuse serve --model "Live=$XASR_DIR" --task realtime --device cpu
```

语音模型使用独立的模型块。路径可以是 Cohere GGUF 文件或下文生成的 X-ASR 权重目录。两个块引用同一实际路径时只加载一次。可以在 `/health` 查看公开名称和实际设备。

- `--model File=PATH --task transcribe` 发布文件转写入口。请求的 multipart 字段 `model` 必须精确匹配 `File`。
- `--model Live=PATH --task realtime` 发布实时入口，默认由 Live 同时承担预览和定稿。添加 `--final File` 后才由 File 定稿。客户端不能覆盖定稿选择。
- `--device auto` 按权重格式选设备，显式指定 `cpu`、`cuda` 或 `rocm` 时必须匹配权重和实际后端。

连接 `ws://127.0.0.1:8000/v1/realtime?intent=transcription`，发送音频前先绑定实时模型。模型名区分大小写，不能用文件转写名或未注册的别名替代。后续局部更新可沿用已绑定的名称。旧版 `transcription_session.update` 使用 `session.input_audio_transcription.model`。音频为 **24 kHz 单声道小端 PCM16**，去掉 WAV 头后按块 Base64 编码。服务端重采样到 16 kHz。

```json
{"type":"session.update","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"Live","language":"zh"}}}}}
```

- 默认使用简单能量 VAD，保留 300 ms 前缀，静音 500 ms 后提交，连续讲话约每 3 秒切段。客户端应持续发送静音帧，停止采集时可用 `input_audio_buffer.commit` 提交尾音。
- 未开启预览时，每段先收到 `input_audio_buffer.committed`，随后收到一次完整的 `conversation.item.input_audio_transcription.delta` 和 `.completed`。展示最终字幕时只取 `.completed.transcript`，用 `item_id` 和 `previous_item_id` 关联各段。转写失败返回 `.failed`，请求错误返回 `error`。
- 设置 `audio.input.turn_detection` 为 `null` 可按客户端节奏手动提交，每段 10 ms 至 35 秒。`input_audio_buffer.clear` 丢弃未提交的音频。最多同时连接 8 路，120 秒无收发自动断开。

**边说边预览，松手后定稿**。在 `session` 顶层设置 Perfuse 扩展 `"live_preview": true`，并将 `audio.input.turn_detection`（旧版为 `session.turn_detection`）设为 `null`。每次提交最多 120 秒。适用于支持用终稿替换临时文本的客户端。

- X-ASR 160 ms 在 CPU 和 CUDA 上都支持增量预览，首轮需要约 300 ms 音频，随后按 160 ms 分块解码。首字还需要等待语音和模型上下文。若连续两帧的首词候选一致且分数足够高，服务会先显示候选，后续预览可能修正它。候选不参与解码历史和定稿。每条录音都有独立缓存，清空或提交后重置。
- 如果实时模型是 Cohere 或 X-ASR 1920 ms，首次积累 3 秒音频后生成全文预览，之后根据录音长度每 0.5 至 3 秒刷新。
- `conversation.item.input_audio_transcription.preview` 的 `transcript` 是当前完整草稿，请按 `item_id` 替换显示。短录音可能直接定稿。每个连接最多有一次预览在排队或执行。
- 停止录音时发送 `input_audio_buffer.commit`。服务端保留全部音频，提交后按文件转写流程重新识别，超过 35 秒时在低能量位置分段。收到 `.completed` 后，用 `transcript` **替换**该条目的全部预览，再送去润色。若发送 `input_audio_buffer.clear`，客户端也应清除对应预览。

#### X-ASR 中英文流式预览与 CUDA 定稿

[官方 X-ASR-zh-en](https://huggingface.co/GilgameshWind/X-ASR-zh-en/tree/main/deployment/models) 的 160 ms 和 1920 ms 导出使用相同的 FP32 权重，区别在于编码器分块和上下文。1920 ms 是这里使用的最长分块，仍按流式模型解码。

X-ASR 支持 `auto`、`zh`、`en` 和 `clean` 模式，公开模型 ID 由部署配置决定。首次准备模型时使用 Python 从官方 ONNX 文件离线提取和重排权重。推理无需 Python、ONNX Runtime 或 sherpa-onnx。服务根据目录中的权重格式选择后端。

- CPU 160 ms 用纯 Blood 执行 Fbank、Zipformer 编码和 RNN-T 贪心解码。较大的矩阵按输出通道分为四份，在现有任务池内并行计算。权重支持 FP16 和 FP32 两种存储格式，累加均使用 FP32。
- CUDA 160 ms 用 FP8 存储编码器的大矩阵权重，按矩阵形状选择 Tensor Core（FP16 乘法、FP32 累加）或 warp 点积。各连接共享权重，分别保存解码历史。
- CUDA 1920 ms 使用 FP32 权重，在 GPU 上并行处理长分块并解码。

**推荐组合**。将 `ASR_MODEL` 设为 Cohere GGUF 文件路径，准备 160 ms 权重并启动服务。

```sh
cache="$HOME/.cache/perfuse"
download_xasr() {
  ms="$1"
  mkdir -p "$cache/xasr-$ms"
  for file in "encoder-${ms}ms.onnx" "decoder-${ms}ms.onnx" "joiner-${ms}ms.onnx" tokens.txt; do
    curl -fL "https://huggingface.co/GilgameshWind/X-ASR-zh-en/resolve/main/deployment/models/chunk-${ms}ms-model/$file" \
      -o "$cache/xasr-$ms/$file" || return 1
  done
}
download_xasr 160
uv run --no-project --python 3.13 --with onnx --with numpy python pkg/backend_cuda/csrc/pack_xasr.py \
  --chunk-ms 160 --fp16 "$cache/xasr-160" "$cache/xasr-160-fp16"
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --model "File=$ASR_MODEL" --task transcribe \
  --model "Live=$cache/xasr-160-fp16" --task realtime --final File
```

`--fp16` 只用于离线打包。需要保留原始 FP32 精度时，去掉该选项并将输出写入另一个目录，例如 `$cache/xasr-160-blood`，再把相应路径作为实时模型的路径。每个目录只存放一种权重。

**可选的 CUDA 增量预览**。复用上面下载的 160 ms 文件，定稿继续使用 Cohere。这里只给打包脚本传入 `--fp8`。

```sh
uv run --no-project --python 3.13 --with onnx --with numpy python pkg/backend_cuda/csrc/pack_xasr.py \
  --chunk-ms 160 --fp8 "$cache/xasr-160" "$cache/xasr-160-fp8"
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --model "File=$ASR_MODEL" --task transcribe \
  --model "Live=$cache/xasr-160-fp8" --task realtime --final File
```

**可选的原生 CUDA 定稿**。使用同一构建和上面的下载函数。请将两个版本存入不同目录。

```sh
download_xasr 1920
uv run --no-project --python 3.13 --with onnx --with numpy python pkg/backend_cuda/csrc/pack_xasr.py \
  --chunk-ms 1920 "$cache/xasr-1920" "$cache/xasr-1920-native"
build/perfuse serve --model "qwen4-35b-a3b=$MODEL" --model "File=$cache/xasr-1920-native" --task transcribe \
  --model "Live=$cache/xasr-160-fp16" --task realtime --final File
```

运行原生 CUDA 回归检查时，提供一段 10 ms 至 35 秒的单声道 16 kHz PCM16LE 录音，以及该模型的已知转写文本（忽略空格）。检查覆盖取消后复用、语音结果、最短和最长静音输入。

```sh
cmake --build pkg/backend_cuda/csrc/build --target check_xasr
pkg/backend_cuda/csrc/build/test_cuda_xasr "$cache/xasr-1920-native" "$PCM_FILE" "$EXPECTED_TEXT"
pkg/backend_cuda/csrc/build/test_cuda_xasr "$cache/xasr-160-fp8" "$PCM_FILE" "$EXPECTED_STREAM_TEXT" --stream
```

#### 实时转写示例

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
                    "transcription": {"model": "Live", "language": "zh"},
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

聊天和补全接口按字段独立选择参数，优先级从高到低为 **HTTP 请求 > 模型目录下的 `generation_config.json` > 下表中的引擎默认值**。缺失或为 `null` 的字段沿用下一层的值。显式的 `0` 会生效，例如 `"top_k":0` 只取消候选数量限制，仍沿用模型的 `top_p`。

模型配置中的采样字段与下表的 HTTP 字段同名。模型指定 `do_sample: false` 时默认使用贪心解码，仍可通过请求指定温度。生成长度取模型的 `max_new_tokens`，不使用包含输入长度的 `max_length`。

| HTTP 字段 | 默认值与范围 |
| --- | --- |
| `temperature` | `1.0`（范围 `0..2`，`0` 为贪心解码） |
| `top_p` | `1.0`（范围 `(0, 1]`） |
| `top_k` | `0`（不限制） |
| `presence_penalty` | `0.0`（范围 `[-2, 2]`） |
| `frequency_penalty` | `0.0`（范围 `[-2, 2]`） |
| `repetition_penalty` | `1.0`（`> 0`） |
| `seed` | `0`（随机；需复现时指定非零值） |
| `max_tokens`、`max_completion_tokens` | 聊天 `512`，续写 `256`（两者同传优先后者） |

## 接入其他模型

默认的 `perfuse` 可执行文件使用 CUDA 和内置 Qwen 协议。要接入其他架构，可以在自己的 Blood 入口装配以下服务，继续使用现有 HTTP、调度和缓存实现。

1. 实现 [`core.ModelRunner`](pkg/core/src/runner.blood)。`inspect_model` 返回模型元数据，在 `ModelMeta.architecture` 声明 `ArchSpec`，供加载前规划 KV 池。`load_model` 按 `LoadRequest` 装载权重，失败时释放已创建的资源，成功时交出 `LoadedModel`。普通批次通过 `submit_step` 提交、`collect_step` 领取，序列和模型分别由 `release_seq`、`destroy_model` 释放。
2. 如果支持投机轮，在加载结果中设置 `Speculation`，声明草稿宽度、批次上限、是否能验证带适配器的请求，以及能否在普通贪心步内验证。默认关闭。[引擎测试](pkg/engine/src/engine_tests.blood)里的内存后端示范了如何在无权重文件和 GPU 的情况下接入并验证调度。
3. 模型没有内置聊天协议时，省略 `ArchSpec.chat_protocol`，在 `api.serve_with_adapters` 外用 `provide` 装配分词器、对话模板和输出解析器。只读 `Vocabulary` 供解码器和文法索引共用，ID 必须和模型及编码器一致。普通文本输出可直接使用 `OutputCodec.Text`。详见[文本协议接入示例](pkg/api/README.md)。

生成模型共用调度、分页生命周期、文法和停止规则。每个后端都必须显式填写 `ArchSpec.prefix_stable`。只有前缀上的 KV 独立于混批、分块和后缀时才可声明为真。需要循环状态的模型还须提供同一位置的检查点。前向图应能返回 logits，让采样层继续应用文法掩码和惩罚。用[缓存契约](pkg/engine/src/cache_contract_tests.blood)和[投机调度契约](pkg/engine/src/round_contract_tests.blood)检查控制面，用 `check_prefix` 和 `check_concurrent` 对应的 CUDA 测试程序检查完整 logits 及图重放，再按[跨模型验收说明](benchmarks/README.md#4b-与-35b-的-http-功能验收)测试实际模型。

## 测试与基准

### 推理正确性验收

在刚启动的服务上运行 [HTTP 验收工具](benchmarks/README.md#推理正确性验收)。比较两个版本时，分别用相同的模型、词表和服务参数启动，保留首次通过的报告作为基准。

```sh
python3 benchmarks/verify.py --model qwen4-35b-a3b --output build/reference.json
# Restart the server with the candidate build and an empty prefix cache.
python3 benchmarks/verify.py --model qwen4-35b-a3b --baseline build/reference.json --output build/candidate.json
```

非流式聊天和续写请求可设置 `"return_token_ids": true`。响应的 `choices[0].token_ids` 按顺序记录引擎送到 HTTP 层的生成 token，包含解码时被过滤的特殊标记以及触发 `stop` 的 token，不包含输入和引擎截留的 EOS。因此数组长度可能比 `usage.completion_tokens` 少一。默认省略该字段，与 `stream: true` 同时启用会返回 400。

要比较量化或内核改动造成的数值差异，可用[离线评分工具](app/score/README.md)逐位置输入同一串 token，在完整词表上比较 KL 散度和首选 token 的一致率。运行 `python3 -m unittest discover -s benchmarks` 可在无 GPU 环境下验证两套工具能否识别注入的故障。

### 性能与回归测试

[公开数据性能基线 public-v1](benchmarks/README.md#公开数据性能基线-public-v1) 使用独占 GPU 的无 ASR 服务，分别报告 ShareGPT、WikiText-2 和公开 Agent 对话。语音转写和业务回放属于独立测试。

[单卡批量推理优化计划](docs/plan.md)记录整批完成时间、与 ExLlamaV3 镜像的对照，以及预填分块和尾部调度的实验设计。

Blood 控制面与调度器测试：

```sh
blood check && blood lint && blood test
```

可设置 `PERFUSE_QWEN4_TOKENIZER` 指向真实的 Qwen4 词表文件，再运行 `BLOOD_NO_VERDICT_CACHE=1 blood test -k Qwen4-sized`。默认使用内置测试词表。

有完整 Qwen4 FITQ 快照时，可同时验证真实分片头、清单和原始词表。

```sh
PERFUSE_FITQ_MODEL="$MODEL" PERFUSE_QWEN4_TIKTOKEN_DIR="$MODEL" BLOOD_NO_VERDICT_CACHE=1 blood test
```

原生 CUDA 数值与集成测试请串行运行，避免多个进程争用显存。设置 `DFLASH2_MODEL` 指向草稿模型目录可额外校验真实权重。并发、投机解码、DFlash2 和 Q5_K 的计时基准通过 `--bench` 开启。

```sh
cmake --build pkg/backend_cuda/csrc/build --target \
  check_fitq check_qwen4_kv check_dflash2 check_speculative check_concurrent check_prefix check_state_cache check_logit_mask check_q5_k

pkg/backend_cuda/csrc/build/test_cuda_fitq
pkg/backend_cuda/csrc/build/test_cuda_qwen4_kv
pkg/backend_cuda/csrc/build/test_cuda_dflash2
pkg/backend_cuda/csrc/build/test_cuda_speculative
pkg/backend_cuda/csrc/build/test_cuda_concurrent
pkg/backend_cuda/csrc/build/test_cuda_prefix
pkg/backend_cuda/csrc/build/test_cuda_state_cache
pkg/backend_cuda/csrc/build/test_cuda_logit_mask
pkg/backend_cuda/csrc/build/test_cuda_q5_k --gguf "${ASR_MODEL:?请设置 GGUF 文件路径}"
```

### RTX 5070 Ti（SM120）远程验证

在本机用 Docker 构建，远端仅需 CUDA 12.8 运行库、PNG/WebP 运行库、rsync 和兼容的 NVIDIA 驱动。先把 DFlash2 快照放在远端 `~/perfuse-sm120/draft/`。脚本会更新该目录旁的 `bin/`，关闭 PTX JIT 并串行运行包括 FITQ 和前缀一致性在内的 CUDA 测试，不启动常驻服务。

```sh
# Build the image once on the development host.
docker build -t perfuse-sm120:verified -f tests/Dockerfile.sm120 tests
tests/sm120.sh 5070
```

实测 CUDA 12.8 的 ptxas 在 SM120 上未通过大量并列分数的 Top-K 一致性测试。使用 ptxas 13.2 组装内核、链接 CUDA 12.8 运行库后通过。更换工具链时使用新的构建目录，避免复用旧的 CUDA 产物。

在远端用 Qwen4-35B-A3B EXL3-v3 2.5 bpw（16GB 版）测试时，将完整快照放到 `~/perfuse-sm120/model/`。以下配置保留视觉和 MTP，监听本机回环地址，不加载 ASR。

```sh
cd ~/perfuse-sm120
LD_LIBRARY_PATH="$PWD/bin:/usr/local/cuda/lib64" CUDA_DISABLE_PTX_JIT=1 \
  bin/perfuse serve --host 127.0.0.1 --port 38082 --concurrent 4 --model "qwen4-35b-a3b=$PWD/model" \
  --vision --mtp --offload auto \
  --kv-cache-dtype int4 --kv-cache-tokens 32K --max-batched-tokens 512
```

改用 DFlash2 时，将 `--mtp` 替换为 `--draft "$PWD/draft"`。该快照在 5070 Ti 上启动时应看到 `embedding_mib=970, vision_layers=0` 和 `experts=0`。长前缀反复复用时，可将 KV 参数改为 `--kv-cache-tokens 128K --gpu-kv-tokens 32K --context 32K`，用主机内存多保留 96K 冷缓存。详见[实机记录](docs/plan.md)。

完整的 HTTP 吞吐、延迟、前缀复用、回答质量与语音转写实测记录见 [benchmarks/README.md](benchmarks/README.md)。
