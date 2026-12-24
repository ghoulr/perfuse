# Perfuse

Perfuse 是面向单卡本地推理的 OpenAI 兼容服务。Blood 负责请求、分词、调度和资源所有权，原生 CUDA 后端执行模型、采样和 KV 缓存操作。

目前在 RTX 4090 上验证了 Qwen4-35B-A3B EXL3 的文本推理和量化 Engram，以及 Qwen3-VL-4B BF16 和 EXL3 的文本与 JPEG 输入。35B 的 CUDA 接口可选用内置单层 MTP 生成候选，服务端尚未启用投机解码。35B 暂不支持视觉或跨请求前缀复用。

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

将 `MODEL` 设为本地模型快照目录。35B 需要完整的 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB`，包括独立的 Engram 数据。以下两条命令依次运行。

```sh
build/perfuse-cli --model "$MODEL" --prompt "法国的首都是哪里？" --max-tokens 32
build/perfuse-server --model "$MODEL" --port 8000
```

### 调度模式

默认的 `--mode solo` 优先推进第一条请求，第二条可同时运行，后续请求依次排队。指定 `--max-num-seqs 1` 可限制为单路。若希望同时处理更多请求，使用 `--mode parallel`，默认最多 16 路连续批处理，可通过 `--max-num-seqs` 调整。两种模式都用 `--max-queue` 限制在途请求总数，默认 64，超过上限返回 HTTP 429。

### 请求示例

服务默认只监听本机。用 `--model-id` 覆盖自动选择的模型名。以下示例使用 35B 的默认名称。

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"法国的首都是哪里？"}],"temperature":0,"max_tokens":32,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}'
```

`--max-seq-len` 控制单条序列长度，服务端默认 4096 个 token，CLI 默认 2048 个 token。服务端的 `--num-kv-blocks` 默认给所有序列共享 512 个块，每块 16 个 token。调大上下文时需同时考虑 KV 容量和剩余显存。

## 同时提供语音转写

已有 CrispASR 加载 Cohere Transcribe 2 时，用 `--asr-port` 指定它在本机监听的端口。Perfuse 通过独立的 HTTP 工作线程把转写交给这个进程，两者须使用不同端口。以下示例使用较小的 KV 池，给同卡的语音模型留出显存。

```sh
build/perfuse-server --model "$MODEL" --port 8000 --asr-port "$ASR_PORT" \
  --num-kv-blocks 128 --max-seq-len 2048 --max-batched-tokens 128

curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F language=auto -F response_format=json \
  -F "file=@${WAV_FILE};type=audio/wav"
```

转写请求使用 multipart 表单，每个请求体上限为 64 MiB。开启转写后，同时打开的 HTTP 连接总数上限为 `--max-queue` 加 16，默认 80。`/health` 的 `llm_ok` 和 `asr_ok` 分别表示两个服务的可用性。语音后端离线时，转写返回 502，模型列表只显示语言模型，聊天仍可用。省略 `--asr-port` 时关闭转写入口。

## 验证 GGUF 和 Q5_K

`pkg/gguf` 通过只读映射解析 GGUF v3，支持 F32、F16 和 Q5_K。CUDA 投影直接读取压缩块。以下命令用 Cohere Transcribe 2 的 `cohere-transcribe-2-q5_k.gguf` 校验数值，可额外传入 `--ggml-lib` 指定本机的 `libggml-base.so.1` 作为对照。这个测试只覆盖权重和投影。原生 Cohere CUDA 后端另提供异步转写接口，支持 16 kHz 单声道 PCM16、自动语言和 clean 模式，单段时长为 10 毫秒到 35 秒。

```sh
cmake --build pkg/backend_cuda/csrc/build --target check_q5_k
pkg/backend_cuda/csrc/build/test_cuda_q5_k --gguf "${ASR_MODEL:?请设置 GGUF 文件路径}"
```

## 性能对照

[单路 HTTP 基准](benchmarks/README.md)提供固定提示集、计时方法和 RTX 4090 实测记录。
