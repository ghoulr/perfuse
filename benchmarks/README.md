# HTTP 基准

## 35B 单路聊天

用 Python 3 标准库向 OpenAI 兼容服务逐条发出流式请求。默认的 `solo-35b-v1` 提示集覆盖短问答、代码和超过 QSA 阈值的长输入。

### 复现

先启动服务。这里给 35B 分配 32,768 个 token 的共享 KV 池，测试期间关闭语音模型和前缀复用。GPU 应由当前服务独占，其他推理服务分时运行。

```sh
build/perfuse-server --model "$MODEL" --mode solo --port 8000 \
  --max-seq-len 32768 --num-kv-blocks 2048 --no-prefix-caching
```

在另一终端运行客户端。切换引擎时保持提示、采样、请求数和计时方式一致。

```sh
python3 benchmarks/http_sse_bench.py \
  --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b \
  --warmup 1 --runs 3 --temperature 0 --top-p 1 --seed 42 \
  --thinking-mode off --record-vram --gpu-index 0 \
  --label perfuse-solo --output /tmp/perfuse-solo.json
```

用 `--cases short_chat,code_gen` 选择子集。默认调用 `/v1/chat/completions`，选择 `--endpoint completions` 时会将消息拼成文本发给 `/v1/completions`，两组结果应分开记录。其他选项见 `--help`。

### 计时方法

- TTFT 从发送请求算到首个非空正文或思考片段，跳过只含角色的 SSE 事件。全程耗时截止到 `[DONE]` 或收到结束原因后关闭流。
- 生成速度为服务报告的输出 token 数减一，除以首个片段到流结束的时间。一次返回多个 token 时此值是估算。只有一个片段时不计算生成速度。
- 服务未提供有效用量时，客户端显示每秒非空片段数 `chk/s`。ITL 统计片段间隔，`tok/chk` 是每个片段的平均 token 数。
- `det` 比较预热后各轮正文和思考文本的哈希。哈希相同只能说明重复运行稳定。显存取测试前后整卡快照，不能反映峰值。

### 首轮记录

同一张 RTX 4090，关闭思考与跨请求复用。每题预热一次，取三次中位数，所有请求均按输出长度上限结束。每个单元格依次列出 **TTFT 毫秒 / 生成 token 每秒 / 全程毫秒**。

| 引擎与 KV | 短问答 62 → 128 | 代码 94 → 256 | 长输入 6368 → 192 |
| --- | ---: | ---: | ---: |
| Perfuse `0604d6a` FP16，无草稿 | 37.5 / 128.6 / 1026.0 | 54.9 / 127.6 / 2052.8 | 3494.7 / 124.8 / 5025.4 |
| Seppia 0.8.3 BF16，无草稿 | 22.8 / 245.6 / 539.8 | 34.4 / 247.2 / 1066.2 | 316.5 / 230.7 / 1144.6 |
| Seppia 0.8.3 INT8，无草稿 | 22.9 / 245.7 / 539.8 | 34.6 / 247.1 / 1066.7 | 308.0 / 231.7 / 1132.5 |
| Seppia 0.8.3 BF16，MTP | 23.2 / 361.9 / 374.1 | 34.7 / 590.5 / 466.6 | 362.9 / 545.2 / 713.3 |
| Seppia 0.8.3 INT8，MTP | 22.9 / 377.7 / 359.2 | 34.9 / 580.0 / 474.6 | 318.5 / 570.6 / 653.2 |

**两边权重不同。** Perfuse 用 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB`，快照 `04ded290`，包括 5-bit 投影、mul1 码本和量化 Engram。Seppia 0.8.3 在第一层报 `unsupported bitrate 5`。0.8.4 的加载代码还要求 mcg、共享专家缩放和未量化的 PLE。Seppia 因此用 `unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ4_XS` 两个分片，快照 `3260a77d`。结果仅供日用配置对照，无法证明同权重速度或同等回答质量。

复现 Seppia 时，先停止上面临时启动的 Perfuse 实例，再在同一端口运行以下命令。将 `GGUF` 设为第一个分片，两个分片放在同一目录。分别组合 `KV=bf16` 或 `KV=int8` 与 `DRAFTER=none` 或 `DRAFTER=mtp`，复用上面的客户端命令并更换报告名。

```sh
KV=bf16
DRAFTER=none
seppia serve "$GGUF" --host 127.0.0.1 --port 8000 --model-id qwen4-35b-a3b \
  --quant "kv=$KV" --drafter "$DRAFTER" --max-batch 1 --ctx 32768 \
  --vision off --cache-isolation off --checkpoint-slots 0 --kv-host-budget off \
  --kv-disk off --default-effort off --temperature 0 --top-p 1
```

Seppia 的 BF16 KV 和 MTP 组合在长输入时将 KV 从 128 页扩至 640 页，每层 GPU 专家缓存从 256 个槽位缩至 248 个。各配置内输出哈希稳定，切换 KV 或 MTP 后部分回答发生变化。

## 语音转写

用 Python 3 标准库测试 `/v1/audio/transcriptions`。按[双模型配置](../README.md#同时提供语音转写)启动服务后，将 `WAV_FILE` 指向单声道 16 kHz PCM16 WAV。客户端会把音频发送到指定服务。JSON 报告只含模型名、轮数、时长、耗时、音频和转写文本的 SHA-256，不写出文件名、音频或正文。

```sh
python3 benchmarks/http_asr_bench.py --base-url http://127.0.0.1:8000 \
  --model cohere-transcribe-2.0 --warmup 2 --runs 7 "$WAV_FILE" > /tmp/transcription.json
```

可一次传入多份 WAV，按顺序逐一预热和测量。每个请求使用新连接、`language=auto` 和 JSON 响应。计时从发送请求前到收到完整响应体，包含建连和上传，文件读取、multipart 组装、JSON 解析和计算哈希在计时外。P95 按排序后的样本线性插值。比较时先检查音频哈希一致，再核对各自的文本哈希集合。多个文本哈希说明重复请求有不同结果。

### 同权重对照

RTX 4090 24 GiB、CUDA 13、Perfuse `0218eb9`，两边均用 `cstr/cohere-transcribe-2.0-GGUF` 快照 `2965d845` 的 Q5_K，自动识别语言、clean 模式。35B 使用前文的 EXL3 权重，Solo 常驻，`--num-kv-blocks 128 --max-seq-len 2048 --max-batched-tokens 128`。两套配置分时运行。Perfuse 在同一进程里运行两个模型。对照组的 Perfuse 只加载 35B，客户端直接请求单独启动的 CrispASR CUDA 服务。对照二进制 SHA-256 为 `9a7db4ff46c8827db49f677d589c18d2c89962628f0fe213cfa3b0d33cd51718`。

```sh
CRISPASR_COHERE_V2_BATCH=1 CRISPASR_COHERE_V2_ENC_FLASH=1 \
  crispasr --server --host 127.0.0.1 --port 8001 -m "$ASR_MODEL" \
  -t 8 -l auto --transcript-mode clean -nt
```

将客户端的 `--base-url` 改为 `http://127.0.0.1:8001` 即可复测对照组。下面用[公开 JFK 样例](https://github.com/CrispStrobe/CrispASR/blob/cb395894c68ad1feb2cb04eacaba71102aeae615/samples/jfk.wav)的 11 秒原件，短片段从开头截取，长片段重复 PCM 后截取。每组预热 2 次、测 7 次。表内为 **中位数 / P95，单位毫秒**。六组的转写文本均相同。

| 音频 | Perfuse | CrispASR | 中位耗时比（对照 ÷ Perfuse） |
| --- | ---: | ---: | ---: |
| 1 秒 | 12.12 / 12.13 | 43.76 / 44.97 | 3.61× |
| 3 秒 | 16.80 / 16.84 | 75.17 / 82.64 | 4.47× |
| 6 秒 | 21.36 / 21.38 | 120.56 / 126.88 | 5.64× |
| 11 秒 | 32.40 / 32.41 | 155.44 / 158.58 | 4.80× |
| 22 秒 | 63.96 / 64.00 | 273.40 / 279.21 | 4.27× |
| 35 秒 | 94.84 / 94.88 | 367.83 / 377.03 | 3.88× |

### 公开语料与质量

从 [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data)（CC BY 4.0）的 `cmn_hans_cn` 与 `en_us` 各取 `audio/test.tar.gz` 内按归档顺序与 `test.tsv` 匹配的前 100 段，转为上述 WAV 格式。先用 JFK 预热两次，然后交替发送中英文片段，每段连续测三次，取中位数。共 2,058.72 秒音频。两个服务各自的三次结果都稳定，195/200 段逐字相同。Perfuse 在 200 段中均更快，逐段中位数之和为 7.63 秒，对照为 32.84 秒，耗时比 4.30×。

| 语种 | Perfuse 中位数 | CrispASR 中位数 | Perfuse 错误率 | CrispASR 错误率 |
| --- | ---: | ---: | ---: | ---: |
| 普通话 | 38.95 ms | 168.70 ms | 字错率 222/3502 | 字错率 222/3502 |
| 英语 | 32.07 ms | 148.15 ms | 词错率 65/2136 | 词错率 66/2136 |

质量另用转写正文与 `test.tsv` 第三列计算编辑距离，无法从哈希还原。两侧统一做 NFKC 和小写转换。普通话保留字母和数字后按字符计，英语删除直撇号和右单引号，将其他非字母数字视作分隔符后按词计。错误率为总编辑次数除以总参考单元数。这是固定子集上的检查，未覆盖完整测试集。

### 并发与数据传输

- 对 35B 发出关闭思考、贪心采样、最多 160 token 的流式聊天请求，提示为 `Write a numbered list of 200 animals. Start with the number 1.`。310 毫秒后插入 11 秒转写，确认聊天全程重叠。去掉首轮后取 3 轮中位数。转写用时 42.1 / 358.7 毫秒，聊天到最后一个正文片段为 1,168.3 / 1,210.7 毫秒，聊天最长片段间隔为 11.0 / 9.4 毫秒。各项均按 Perfuse / 对照组排列。
- 另用 35 秒转写和同一聊天请求测显存，NVML 约每 5 毫秒采样。整卡空闲基线 2,714 MiB，观测峰值 23,744 / 24,305 MiB，进程退出后回到基线。采样可能漏掉瞬时峰值。
- 单独用 CUPTI 记录 4 次 11 秒转写的显式复制，排除权重加载。每次 Perfuse 上传 1 次共 352,024 字节，无显式回拷，设备向主机映射缓冲区写入 26 个 token 与长度，共 108 字节。CrispASR 每次上传 106 次共 35,185,592 字节，回拷 172 次共 104,220,672 字节。复制记录不等于总线流量，也无法单独解释全部加速。
