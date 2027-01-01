# Qwen4 MTP 服务与数值基线

本页分别记录 Perfuse 的服务吞吐与官方 ExLlamaV3 的离线数值对齐。两项实验使用 RTX 4090 和 Mia Qwen4-35B-A3B EXL3 v3 3.0 bpw。

## 服务测试

参考 [vLLM bench serve](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) 统计服务吞吐、TTFT、TPOT 和端到端延迟。参考 [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) 和 [ExLlamaV3 perf](https://github.com/turboderp-org/exllamav3/blob/master/eval/perf.py) 区分预填和生成负载。这里测量 HTTP 全程，包含排队、分词和流式输出。固定长度突发请求不能代表持续到达的负载或裸内核吞吐。

Perfuse 的历史服务基线基于 `2b4e256`，温度 0.7、top-p 0.8、top-k 20。当前版本复测时请核对模型目录的采样默认值。

```sh
# Warm the memory-mapped Engram table on a host with sufficient free RAM.
cat "$MODEL/ngram_embedding.safetensors" >/dev/null
fincore -bo RES,SIZE,FILE "$MODEL/ngram_embedding.safetensors"
build/perfuse serve --port 38982 --concurrent 16 --max-queue 550 --model "qwen4-35b-a3b=$MODEL" \
  --mtp auto --offload 0 --kv-cache-dtype int4 --kv-cache-tokens 256K \
  --context 64K --max-batched-tokens 2048 \
  --vision --image-max-pixels 0 --no-prefix-caching
```

在另一终端运行基准。

```sh
perfuse bench mtp --base-url http://127.0.0.1:38982 --output short.json
perfuse bench mtp --base-url http://127.0.0.1:38982 --output long.json \
  --records 240 --concurrency 1 4 --tokens 32
```

- 短输入按车道轮换数据库、Python、中文科普、数学四项任务，输出 128 token。单路只测第一题。长输入用 240 条合成读数逆序提取，实际输入 2800 token，输出 32 token。该项偏重预填，四路可能错开生成。
- 每档同时放行，预热一批，再测三批。每批换请求编号。对照需逐批核对请求 SHA-256、各路输入长度、缓存命中和实际输出长度。提前停止、缺失 SSE 结束标记或用量均报错。采样随机，输出哈希仅供诊断。
- 吞吐取每批总输出 token 除以整批耗时的中位数。延迟汇总全部计时请求，TTFT 从发出至首个非空片段，TPOT 为首字至流结束耗时除以输出 token 数减一，E2E 为发出至流结束耗时。P95 是小样本描述统计。另查 `overlap_min` 确认实际输出窗口重叠。
- 文件页缓存与 KV 前缀缓存独立。Perfuse 按需映射约 9.8 GiB 的 Engram 表，因此切换引擎后必须记录文件驻留情况，单轮 HTTP 预热不足以填满它。仅在内存充足时预读。冷启动复测单独报告。

## RTX 4090 实测

每个档位为三批端到端输出 token/s 的中位数。短输入每批的输出窗口均达到目标并发。三组 Perfuse 均已预读 Engram，关闭跨请求前缀复用。以下三组所有请求的 KV 命中均为 0。各批请求摘要和逐路输入、输出 token 数均核对一致。

| 方案 | 1 路 | 4 路 | 8 路 | 16 路 | 16 路 TTFT P50 | 16 路 TPOT P50 | 16 路 E2E P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perfuse 原版 | 445.7 | 687.3 | 967.2 | 797.3 | 80 ms | 16.82 ms | 2549 ms |
| Perfuse 仅限制验收行数 | 457.8 | 702.5 | 937.3 | 1302.4 | 80 ms | 10.69 ms | 1571 ms |
| Perfuse 限制行数并复用图 | 436.8 | 661.6 | 950.8 | 1387.6 | 80 ms | 9.80 ms | 1469 ms |

- [ExLlamaV3 的 `row_limited`](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/generator/generator.py) 按活动行数收窄草稿。Perfuse 对 9 路及以上的自动 MTP 采用 32 行预算，每路至少留 1 个草稿，仍受现有总步长和 KV 约束。9–10 路最多起草 2 个，11 路起最多 1 个。超过 16 路时最小宽度优先。固定宽度、单路历史匹配与 DFlash2 的宽度策略保持原样。
- 过宽时验证工作量上升，原有批量图也仅覆盖 2–8 路。扩展到总行数不超过 32 的同宽批次后，16 路三批分别为 1367、1406、1388 tok/s。相对原版中位数提升 74.0%，其中限制行数贡献了主要收益，图回放在此基础上再提升 6.5%。1–8 路未改调度，三批波动不足以判断小幅差异。
- 2800 入、32 出的四路提取，Perfuse 原版与优化版分别为 142.3、142.8 tok/s。优化版各批输出窗口至少有 2 路重叠，不能将它解读为持续四路解码。
- **文件驻留影响结果**。一次启动前只有 4 MiB 的 Engram 文件驻留，短测结束时约 829 MiB。优化版 16 路为 886.6 tok/s。该组开启前缀缓存，实际 KV 命中仍为 0。
- 常驻配置另测 4M 总池、128K GPU 热池、视觉、双 ASR、弹性并发、温度 1.0 和 top-p 0.95。8 路和 16 路分别为 489.4、748.2 tok/s，输出均达到 128 token，结束时 LLM 和 ASR 健康。该组仅做容量检查，不能直接套用同配置对照的提升幅度。

## 数值对齐

参考端使用 [ExLlamaV3 官方 1.7.6 发布包](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.6)，PyTorch 2.11.0、CUDA 12.8、CPython 3.13、Linux x86_64。两端在 RTX 4090 上依次加载同一份 [Mia EXL3 v3 3.0 bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw) 权重，使用 4 位 KV。该实验关闭投机，测量固定前缀下的词表分布。

[参考脚本](../tools/qwen4_exl_logits.py) 使用上游分词器分别编码原始问题和固定答案，直接拼接 token ID，不套用聊天模板。两端将问题的最后一个 token 留给首个评分步，之前的输入按 2048 token 分块预填，随后逐步输入相同的答案 token。每个位置比较全词表的 FP16 logits。KL 方向为官方参考分布到 Perfuse 分布。PPL 只统计给定答案的预测位置。Top-1 一致率衡量两个引擎的首选 token 是否相同，无法据此推断任务正确率或相对 BF16 的质量损失。

| 序列位置（从 1 开始） | 数量 | 平均 KL（nat） | Top-1 一致率 | ExLlamaV3 PPL | Perfuse PPL |
|---|---:|---:|---:|---:|---:|
| 全部 | 514 | 0.01312 | 95.91% | 2.9761 | 2.9981 |
| 1–512 | 368 | 0.01461 | 94.84% | 3.9409 | 3.9694 |
| 513–2048 | 71 | 0.00847 | 98.59% | 1.4956 | 1.4865 |
| 2049–4096 | 75 | 0.01025 | 98.67% | 1.4393 | 1.4698 |

共 11 条自建样本，包含中英文问答、代码、数学、工具选择和合成提取。核对 `trace_sha256` 是否为 `e8956532bffa4f4d9bf2e52761fdcc517a5d5237468055f667ea2c2a636a21dc`，输入不同应分开报告。

按[开发指南](../docs/development.md#构建服务)编好原生后端，设置 `MODEL` 指向完整快照。从仓库根目录运行，首次启用 `reference` 会安装官方 GPU 依赖。

```sh
set -e
mkdir -p build/alignment
blood --frozen build score.main --release -o build/score
uv run --project tools --python 3.13 --frozen --extra reference tools/qwen4_exl_logits.py "$MODEL" build/alignment
LD_LIBRARY_PATH="$PWD/pkg/backend_cuda/csrc/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build/score "$MODEL" --trace build/alignment/trace.json > build/alignment/perfuse.f16
OPENBLAS_NUM_THREADS=1 uv run --project tools --frozen --extra reference tools/compare_qwen4_logits.py \
  build/alignment/trace.json build/alignment/exl.f16 build/alignment/perfuse.f16
```
