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

### 3.0 bpw 零卸载与 Seppia 0.8.4

Perfuse `8ac0253` 采用 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw`（`f7c5839d`）。在[单模型命令](#复现)后加 `--draft-model mtp --max-batched-tokens 2048 --offload-mib 0`，分别指定 `--kv-cache-dtype fp16` 和 `--kv-cache-dtype int4`。

Seppia 0.8.4 加载同一份 EXL3 时在第一层遇到 `unsupported bitrate 5`。对照使用上述 Seppia 命令，设 `DRAFTER=mtp`，分别换用同一 GGUF 快照的 `UD-IQ3_XXS` 和 `UD-IQ4_XS`。Seppia 的预填分块为 4,096，日志确认所有层的专家驻留在 GPU，前缀复用为零。IQ3 的部分 MoE 预填回退到 BF16 解量化。按主干专家张量的存储字节和元素数计算，IQ3、IQ4 平均为 3.52、4.33 bit，Perfuse 主干专家使用 3-bit 编码。两边都从主机内存读取 Engram。

同一张 RTX 4090 分时运行，32K 上下文，单路贪心，关闭思考，无视觉和语音。每题预热一次再测三次，取中位数，各组内三轮输出一致。表中依次为 **首字毫秒 / 生成 token 每秒 / 全程毫秒**。

| 引擎与 KV | 短问答 62 → 128 | 代码 94 → 256 | 长输入 6368 → 192 |
| --- | ---: | ---: | ---: |
| Perfuse 3.0 bpw · FP16 | 18.2 / 289.1 / 457.7 | 20.4 / 526.0 / 505.2 | 447.7 / 529.8 / 809.3 |
| Perfuse 3.0 bpw · INT4 | 18.2 / 323.9 / 410.5 | 20.5 / 467.8 / 565.6 | 454.7 / 471.9 / 859.5 |
| Seppia IQ3 · INT8 | 28.1 / 354.5 / 386.3 | 43.3 / 508.5 / 544.8 | 399.6 / 586.4 / 725.4 |
| Seppia IQ3 · BF16 | 28.0 / 404.6 / 341.9 | 43.2 / 543.8 / 512.3 | 408.2 / 576.8 / 739.5 |
| Seppia IQ4 · INT8 | 23.3 / 381.9 / 355.9 | 35.0 / 586.4 / 469.8 | 319.6 / 575.9 / 651.4 |
| Seppia IQ4 · BF16 | 23.1 / 377.3 / 359.7 | 34.9 / 599.2 / 460.4 | 327.9 / 559.5 / 669.5 |

Perfuse FP16 KV 对照 Seppia IQ3 + INT8 KV，短问答、代码和长输入全程分别多 18%、少 7%、多 12%。长输入多出的约 84 毫秒中，约 48 毫秒来自首字等待。Seppia IQ4 + INT8 KV 在这三题的全程均更快。切换权重或 KV 会改变回答和草稿接受率，这些结果只能比较各套配置的实际耗时。

### 双模型同驻

以下是 `75337b5` 的显存容量测试。按[单卡双模型命令](../README.md#24-gib-单卡同时运行-35b-和语音)启动，按表中各行替换权重、上下文和卸载量。3.0 bpw 卸载 970 MiB 的历史结果单列，不计入零卸载性能对照。下表复用同一套流式基准和计时方法，额外指定 `--no-prefix-caching`，语音空闲。使用 INT4 KV 和动态 MTP。启动前将桌面等已有占用补至 2,305 MiB，仅模拟显存占用。整卡物理容量为 24,564 MiB。

| EXL3 v3 · 共享池 | 目标卸载 MiB | 短问答 62 → 128 | 代码 94 → 256 | 长输入 6368 → 192 |
| --- | ---: | ---: | ---: | ---: |
| 24GB · 32K | 1,728 | 19.6 / 330.4 / 404.0 | 22.1 / 482.6 / 550.4 | 460.4 / 495.8 / 845.5 |
| 3.0 bpw · 32K | 0 | 17.8 / 323.3 / 410.6 | 20.2 / 466.4 / 567.0 | 456.9 / 474.8 / 859.1 |
| 24GB · 256K | 4,352 | 44.6 / 181.8 / 743.2 | 56.8 / 312.7 / 872.3 | 542.9 / 246.1 / 1319.1 |
| 3.0 bpw · 256K | 970 | 18.0 / 323.1 / 411.1 | 20.3 / 465.5 / 568.1 | 458.6 / 473.3 / 862.9 |

只有 24GB 版的 256K 配置移走了主干专家，共 1,831 个。长预填会预取下一层的主机专家，解码仍需从主机按需读取。24GB 版在 32K 下三组请求的草稿验收率分别为 51.9%、65.1%、70.7%，对应的片段间隔 P95 为 6.97、7.90、9.81 毫秒。验收率按各题三轮前后 `/health` 的累计接受数增量除以累计提议数增量计算，P95 取三次结果的中位数。

下面两组检查分别启动服务，保留默认前缀缓存。长文组在长文前后都测试短问答和小图，冷首字指长文未命中前缀时的首字时间。长文在开头放入标识符，中间填充数字，末尾要求返回标识符。每项依次发一次冷请求、一次相同请求和一次只改末尾问题的请求。首次预填期间转写 11 秒 JFK。表格组先用短文、小图和约 12K 文本预热，再用两次独立的 3840×2160 JPEG 表格请求取回不同单元格，第一次同时转写 JFK。四组配置都正确取回了标识符和表格内容。

| EXL3 v3 · 共享池 | 实际输入 | 冷首字 | 重复 / 改尾首字 | 长文组峰值 MiB | 4K 组峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24GB · 32K | 32,752 | 2.43 s | 159 / 159 ms | 23,444 | 23,998 |
| 3.0 bpw · 32K | 32,752 | 2.44 s | 159 / 159 ms | 22,054 | 22,618 |
| 24GB · 256K | 262,128 | 26.95 s | 275 / 277 ms | 22,576 | 23,130 |
| 3.0 bpw · 256K | 262,128 | 26.35 s | 270 / 271 ms | 22,824 | 23,388 |

峰值取进程运行期间的整卡读数，包含预占。长文每 100 毫秒、表格每 40 毫秒采样，并在请求完成时补测。短暂的峰值可能漏采。24GB 版 32K 另设 `--image-max-pixels 2097152` 后，表格测试峰值为 23,646 MiB，两次非流式响应从 1.89 / 1.87 秒降到 0.37 / 0.34 秒。两次均正确，未评估缩放对更小字号的影响。

### 35B 两份权重的抽样检查

使用同一张卡、32K、INT4 KV、分块 2,048、MTP、贪心、关闭思考与前缀缓存。Perfuse `1da4962` 读取 v3 的 24GB 版（`04ded290`）和 3.0 bpw 版（`f7c5839d`）。两者使用同一份量化 Engram。3.0 bpw 版的主干专家为 3-bit，MTP 专家仍为 4-bit。

| 计分方式 | 24GB 版 | 3.0 bpw 版 |
| --- | ---: | ---: |
| 聊天，只接受单个大写字母 | 140/240 | 118/240 |
| 其中不符合输出格式的题数 | 65 | 86 |
| 原始续写，取去除前置空白后的首字符 | 182/240 | 182/240 |
| 另用 ExLlamaV3 在聊天模板末尾只比较 A、B、C、D 的 logits | 168/240 | 164/240 |

每种计分方式都使用相同的 240 道题。聊天最多生成 8 个 token，去掉首尾空白，附带解释也判为格式错误。续写不套聊天模板，末尾加换行和 `Answer:` 或 `答案：`，最多生成 4 个 token。原始续写改变了输入格式，只比较四个候选则限制了可选范围。该检查能显示格式遵循对结果的影响，不能用作标准榜单分数。

- [MMLU](https://huggingface.co/datasets/cais/mmlu) test 取 `high_school_geography`、`high_school_world_history`、`high_school_mathematics`、`high_school_physics`、`elementary_mathematics`、`high_school_macroeconomics`、`formal_logic`、`marketing` 各前 15 题。
- [C-Eval](https://huggingface.co/datasets/ceval/ceval-exam) val 取 `high_school_geography`、`high_school_history`、`high_school_mathematics`、`high_school_physics`、`middle_school_mathematics`、`college_economics`、`logic`、`high_school_chinese` 各前 15 题。
- 提示首行为 `Choose the correct answer. Respond only with one uppercase letter A, B, C or D.` 或 `选择正确答案。只输出一个大写字母 A、B、C 或 D。`，空一行接题干，接着每行一个 `A. 选项` 至 `D. 选项`。题干和各选项先去掉首尾空白，保留原始顺序。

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

### 35B 视觉与 MTP 常驻时的复测

在 Perfuse `75337b5` 上重测同一组 200 段 FLEURS。两侧均按[单卡双模型命令](../README.md#24-gib-单卡同时运行-35b-和语音)启动 24GB 版 35B，32K 池、2,048 分块、INT4 KV、视觉、MTP、卸载 1,728 MiB，语言模型保持空闲。对照组去掉 `--asr-model "$ASR_MODEL"`，另起上述 CrispASR CUDA 服务。

逐段 HTTP 延迟的三轮中位数之和为 7.65 秒和 33.28 秒，耗时比 **4.35×**。Perfuse 在 200 段中均更快。两侧各自的转写正文与上面的 2K 配置相同，组间仍有 5 段不同。

另测图像与语音首次使用的开销。24GB 版、256K、INT4 KV、分块 2,048、MTP、视觉、语音、卸载 4,352 MiB，每项在独立进程内测一次。首张 4K 图与已预热的 11 秒语音重叠时，预加载视觉内核等改动（`24a0572`）将转写延迟从 1,026 降到 138 毫秒。已预热的 4K 图与首次 11 秒语音重叠时，预加载语音内核（`0aeae98`）将转写延迟从 1,161 降到 143 毫秒。

### 并发与数据传输

- 对 35B 发出关闭思考、贪心采样、最多 160 token 的流式聊天请求，提示为 `Write a numbered list of 200 animals. Start with the number 1.`。310 毫秒后插入 11 秒转写，确认聊天全程重叠。去掉首轮后取 3 轮中位数。转写用时 42.1 / 358.7 毫秒，聊天到最后一个正文片段为 1,168.3 / 1,210.7 毫秒，聊天最长片段间隔为 11.0 / 9.4 毫秒。各项均按 Perfuse / 对照组排列。
- 另用 35 秒转写和同一聊天请求测显存，NVML 约每 5 毫秒采样。整卡空闲基线 2,714 MiB，观测峰值 23,744 / 24,305 MiB，进程退出后回到基线。采样可能漏掉瞬时峰值。
- 单独用 CUPTI 记录 4 次 11 秒转写的显式复制，排除权重加载。每次 Perfuse 上传 1 次共 352,024 字节，无显式回拷，设备向主机映射缓冲区写入 26 个 token 与长度，共 108 字节。CrispASR 每次上传 106 次共 35,185,592 字节，回拷 172 次共 104,220,672 字节。复制记录不等于总线流量，也无法单独解释全部加速。
