# 35B 单路 HTTP 基准

用 Python 3 标准库向 OpenAI 兼容服务逐条发出流式请求。默认的 `solo-35b-v1` 提示集覆盖短问答、代码和超过 QSA 阈值的长输入。

## 复现

先启动服务。这里给 35B 分配 32,768 个 token 的共享 KV 池，测试期间关闭语音模型和前缀复用。GPU 应由当前服务独占，其他推理服务分时运行。

```sh
build/perfuse-server --model "$MODEL" --mode solo --port 8000 \
  --max-seq-len 32768 --num-kv-blocks 2048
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

## 计时方法

- TTFT 从发送请求算到首个非空正文或思考片段，跳过只含角色的 SSE 事件。全程耗时截止到 `[DONE]` 或收到结束原因后关闭流。
- 生成速度为服务报告的输出 token 数减一，除以首个片段到流结束的时间。一次返回多个 token 时此值是估算。只有一个片段时不计算生成速度。
- 服务未提供有效用量时，客户端显示每秒非空片段数 `chk/s`。ITL 统计片段间隔，`tok/chk` 是每个片段的平均 token 数。
- `det` 比较预热后各轮正文和思考文本的哈希。哈希相同只能说明重复运行稳定。显存取测试前后整卡快照，不能反映峰值。

## 首轮记录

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
