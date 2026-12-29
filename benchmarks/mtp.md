# Qwen4 MTP 服务与数值基线

目标是复测同一权重在不同引擎上的表现。通用文本、长上下文、数值对齐和业务回放分开报告。以下结果适用于单卡 RTX 4090、Mia EXL3 v3 3.0 bpw 和 Checkery ExLlamaV3 1.4.3。Perfuse 对照版基于 `2b4e256`，两版都显式启用 MTP。

## 服务测试

参考 [vLLM bench serve](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) 统计服务吞吐、TTFT、TPOT 和端到端延迟。参考 [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) 和 [ExLlamaV3 perf](https://github.com/turboderp-org/exllamav3/blob/master/eval/perf.py) 区分预填和生成负载。这里测量 HTTP 全程，包含排队、分词和流式输出。固定长度突发请求不能代表持续到达的负载或裸内核吞吐。

两端挂载同一模型目录，均保留视觉、关闭 ASR，无专家卸载，主模型 KV 为 262144 token、4 位，单序列 65536，最大并发 16，分块 2048。关闭思考，采样由服务端设为温度 0.7、top-p 0.8、top-k 20。镜像不接受请求级采样配置。两端常规 MTP 上限均为 7，各自保留原生动态策略、历史匹配和 KV 实现。固定宽度对照另跑一组。

```sh
# Warm the memory-mapped Engram table on a host with sufficient free RAM.
cat "$MODEL/ngram_embedding.safetensors" >/dev/null
fincore -bo RES,SIZE,FILE "$MODEL/ngram_embedding.safetensors"
build/perfuse --model "$MODEL" --model-id qwen4-35b-a3b --port 38982 \
  --mtp auto --offload-mib 0 --kv-cache-dtype int4 --kv-cache-tokens 256K \
  --max-seq-len 64K --max-batched-tokens 2048 --concurrent 16 --max-queue 550 \
  --vision --image-max-pixels 0 --no-prefix-caching --temperature 0.7 --top-p 0.8 --top-k 20
```

对照镜像使用默认模型目录名、Q4、视觉和验证图。设置 `CHECKERY_EXLLAMAV3_CHUNK_SIZE=2048`、`CHECKERY_EXLLAMAV3_SYSMEM_KV_CACHE_MB=0`、`CHECKERY_EXLLAMAV3_DRAFT_NUM_TOKENS=7`。固定宽度时 Perfuse 改为 `--mtp 1`，镜像设置 `DRAFT_NUM_TOKENS=1`、`DYNAMIC_DRAFT=false`、`DRAFT_MAX_ROWS=0`，三个变量均加前缀 `CHECKERY_EXLLAMAV3_`。需要鉴权时，客户端从 `BENCH_API_KEY` 读取令牌。

```sh
build/perfuse-bench mtp --base-url http://127.0.0.1:38982 --output short.json
build/perfuse-bench mtp --base-url http://127.0.0.1:38982 --output long.json \
  --records 240 --concurrency 1 4 --tokens 32
```

- 短输入按车道轮换数据库、Python、中文科普、数学四项任务，输出 128 token。单路只测第一题。长输入用 240 条合成读数逆序提取，实际输入 2800 token，输出 32 token。该项偏重预填，四路可能错开生成。
- 每档同时放行，预热一批，再测三批。每批换请求编号。对照需逐批核对请求 SHA-256、各路输入长度、缓存命中和实际输出长度。提前停止、缺失 SSE 结束标记或用量均报错。采样随机，输出哈希仅供诊断。
- 吞吐取每批总输出 token 除以整批耗时的中位数。延迟汇总全部计时请求，TTFT 从发出至首个非空片段，TPOT 为首字至流结束耗时除以输出 token 数减一，E2E 为发出至流结束耗时。P95 是小样本描述统计。另查 `overlap_min` 确认实际输出窗口重叠。
- 文件页缓存与 KV 前缀缓存独立。该镜像加载后主动释放权重文件页。Perfuse 按需映射约 9.8 GiB 的 Engram 表，因此切换引擎后必须记录文件驻留情况，单轮 HTTP 预热不足以填满它。仅在内存充足时预读。冷启动复测单独报告。

## RTX 4090 实测

每个档位为三批端到端输出 token/s 的中位数。短输入每批的输出窗口均达到目标并发。三组 Perfuse 均已预读 Engram，关闭跨请求前缀复用。镜像保持自身缓存策略，以下四组所有请求的 KV 命中均为 0。各批请求摘要和逐路输入、输出 token 数均核对一致。

| 方案 | 1 路 | 4 路 | 8 路 | 16 路 | 16 路 TTFT P50 | 16 路 TPOT P50 | 16 路 E2E P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ExLlamaV3 1.4.3 | 230.6 | 443.6 | 727.7 | 1112.2 | 247 ms | 11.54 ms | 1843 ms |
| Perfuse 原版 | 445.7 | 687.3 | 967.2 | 797.3 | 80 ms | 16.82 ms | 2549 ms |
| Perfuse 仅限制验收行数 | 457.8 | 702.5 | 937.3 | 1302.4 | 80 ms | 10.69 ms | 1571 ms |
| Perfuse 限制行数并复用图 | 436.8 | 661.6 | 950.8 | 1387.6 | 80 ms | 9.80 ms | 1469 ms |

- [ExLlamaV3 的 `row_limited`](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/generator/generator.py) 按活动行数收窄草稿。Perfuse 对 9 路及以上的自动 MTP 采用 32 行预算，每路至少留 1 个草稿，仍受现有总步长和 KV 约束。9–10 路最多起草 2 个，11 路起最多 1 个。超过 16 路时最小宽度优先。固定宽度、单路历史匹配与 DFlash2 的宽度策略保持原样。
- 过宽时验证工作量上升，原有批量图也仅覆盖 2–8 路。扩展到总行数不超过 32 的同宽批次后，16 路三批分别为 1367、1406、1388 tok/s。相对原版中位数提升 74.0%，其中限制行数贡献了主要收益，图回放在此基础上再提升 6.5%。1–8 路未改调度，三批波动不足以判断小幅差异。
- 2800 入、32 出的四路提取，ExLlamaV3、Perfuse 原版与优化版分别为 117.7、142.3、142.8 tok/s。优化版各批输出窗口至少有 2 路重叠，不能将它解读为持续四路解码。
- **文件驻留改变结论**。镜像退出后直接启动 Perfuse，测前只有 4 MiB 的 Engram 文件驻留，短测结束时约 829 MiB。此时优化版 16 路仅 886.6 tok/s。该组开启前缀缓存，短测实际 KV 命中仍为 0。固定 1 步时，16 路为 1362.2 对镜像 1123.9 tok/s，但该轮的文件驻留量在测量过程中大幅增加，只用于验证同宽执行路径。
- 常驻配置另测 4M 总池、128K GPU 热池、视觉、双 ASR、弹性并发、温度 1.0 和 top-p 0.95。8 路和 16 路分别为 489.4、748.2 tok/s，输出均达到 128 token，结束时 LLM 和 ASR 健康。该组仅做容量检查，不能直接套用同配置对照的提升幅度。

## 数值对齐

[Mia 模型卡](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw) 披露了相对 BF16 的质量评估，未公布可复现的并发速度协议。其 123 条独立 4K 对话覆盖 11 个领域，评分 128946 个助手 token。3.0 bpw 的 KL 为 0.02274 nats、Top-1 一致率为 95.48%、PPL 为 1.9890，BF16 为 1.9880。

本地沿用全词表 teacher forcing 和位置分桶，参考 [ExLlamaV3 qbench](https://github.com/turboderp-org/exllamav3/blob/master/eval/qbench.py)。使用自建的短回答片段和合成提取样本，参考端为相同量化权重的 ExLlamaV3。两端单路、Q4、分块 2048，关闭投机，使用同一份输入和回答 token ID。最后一个提示 token 预测首个回答 token，每步回填给定答案。逐位置以完整 248320 维 FP16 logits 计算 KL(参考 ‖ Perfuse)、Top-1 和真实回答的 PPL。位置从 1 起算，包含提示长度，`>2051` 与常规分桶重叠。该测试衡量目标模型实现差异。另用 `test_cuda_speculative` 检查投机验收和图回放。

本地 11 条自建样本共 514 个回答位置，涵盖中英文、代码编辑与生成、数学、工具选择和结构化提取。回答片段仅用于给定前缀下的概率比较。没有取得 Mia 的原始评估集和 BF16 参考 logits，不能据此推断相对 BF16 的量化损失，也不能将 Top-1 一致率解释为任务正确率。

| 回答位置 | 数量 | KL (nats) | Top-1 一致率 | ExLlamaV3 PPL | Perfuse PPL |
|---|---:|---:|---:|---:|---:|
| 全部 | 514 | 0.01776 | 96.11% | 2.8618 | 2.9117 |
| 1–512 | 368 | 0.01970 | 94.84% | 3.7191 | 3.8051 |
| 513–2048 | 71 | 0.01281 | 100.00% | 1.4301 | 1.5364 |
| 2049–4096（本组均大于 2051） | 75 | 0.01296 | 98.67% | 1.5256 | 1.4346 |

Linux 下从项目根目录执行，需 NumPy、C++17 和本机可访问的 Checkery 镜像。将 `IMAGE` 设为该镜像，`MODEL` 指向权重目录。离线探针复用加载器，在初始化后直接调用 CUDA 后端，写完 logits 即退出。只对下列单条命令设置 `LD_PRELOAD`。

```sh
ROOT=$PWD
mkdir -p build/alignment
g++ -std=c++17 -shared -fPIC -I pkg/backend_cuda/csrc benchmarks/qwen4_perfuse_logits.cpp \
  -ldl -o build/alignment/replay.so
docker run --rm --device nvidia.com/gpu=0 --ipc=host --entrypoint python -w /work \
  -e PYTHONPATH=/app -v "$MODEL:/models/$(basename "$MODEL"):ro" \
  -v "$ROOT/build/alignment:/work" -v "$ROOT/benchmarks:/bench:ro" \
  -v exllamav3-cache:/home/app/.cache "$IMAGE" /bench/qwen4_exl_logits.py
(
  cd build/alignment
  LD_PRELOAD="$PWD/replay.so" LD_LIBRARY_PATH="$ROOT/pkg/backend_cuda/csrc/build" \
    "$ROOT/build/perfuse" --model "$MODEL" --kv-cache-tokens 8192 --max-seq-len 4096 \
    --kv-cache-dtype int4 --offload-mib 0 --mtp 0 --concurrent 1 --max-batched-tokens 2048 --no-prefix-caching
  OPENBLAS_NUM_THREADS=1 python3 "$ROOT/benchmarks/compare_qwen4_logits.py" ids.txt exl.f16 perfuse.f16
)
```
