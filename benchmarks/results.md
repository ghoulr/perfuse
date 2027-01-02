# 单卡性能实测

按各节列出的硬件、模型和负载解读数据。复测方法见[基准指南](README.md)，当前版本的参数见[部署配置](../docs/configuration.md)。

## GLM-5.3-Flash 在 Radeon 8060S 上的表现

Ryzen AI Max+ 395，128 GiB 统一内存，BIOS 显存 96 GiB。使用 [Mia EXL3 2.5 bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw/tree/f286c77acef9b5bfe7db601b137a4c496afd6bd8) 的文本权重。[GLM](../docs/models.md#glm-53-flash) 配置为 4 路、每步最多 2048 个 token。下表为单请求解码速度，排除首 token，预热 1 次后取 2 次的中位数。

| 场景 | 普通解码 (tok/s) | ngram (tok/s) |
| --- | ---: | ---: |
| 短对话 | 20.13 | 20.39 |
| 代码生成 | 20.18 | 20.73 |

这组历史数据使用贪心采样和按需分配的缓存。当前版本的默认采样和分页缓存见[单路普通解码](glm53-kernels.md#单路普通解码)。普通解码使用默认 256K 共享预算。复测投机时增加 `--draft ngram --kv-cache-tokens 512K`，另存结果文件。ngram 从已有文本中寻找重复片段，实际收益取决于匹配率。

```sh
perfuse bench solo --model glm-5.3-flash --cases short_chat,code_gen \
  --temperature 0 --thinking-mode off --warmup 1 --runs 2 --tokens 128 --output build/glm-solo.json
perfuse bench long --model glm-5.3-flash --concurrency 1 --prompt-tokens 8192 \
  --chars-per-token 6.02 --temperature 0 --thinking-mode off --warmup 0 --runs 1 \
  --tokens 48 --output build/glm-long.json
```

普通解码的长文请求共 8,281 个输入 token，缓存命中为零，成功找回文中口令。首 token 用时 18.16 秒，按输入长度除以首 token 时间计算为 455.9 tok/s，含分词与服务开销。

另用 [long.txt](prompts/long.txt) 构造带编号的重复技术段落，在文档中间插入一个口令。服务启用 ngram 和 512K 共享预算，每个长度各测一次单路冷请求，缓存命中均为零。显存每 20 秒采样一次，表中为采样最大值。

| 实际输入 token | 首 token 耗时 | 输入 tok/s | 显存 GiB | 口令 |
| ---: | ---: | ---: | ---: | --- |
| 262,030 | 610.0 秒 | 429.6 | 86.85 | 正确 |
| 524,174 | 1,309.2 秒 | 400.4 | 91.61 | 正确 |

每次长请求后重跑 2 个单路请求和 4 个并发请求，输出均与测试前一致。此项只验证长请求容量、单口令检索和槽位复用。

### 智谱 NextN 草稿层的 BF16 基准

单独提取 [GLM-5.3-Flash-BF16](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/tree/f9fed3bbc82291073373d67452e9f25317ef7577) 第 103–106 号分片中的 `model.language_model.layers.45.*`，共 889 个张量，约 13.84 GiB。复用 Mia 主模型的词嵌入和 EXL3 输出头。草稿专家使用原 BF16 权重，部分稠密投影在加载时转为 FP16。实测将权重拆为 28 个不超过 512 MiB 的分片，按索引逐个加载。整层放在单个文件时，本机曾触发 AMD 驱动常驻内存限制。

四组都设置 `--kv-cache-tokens 32K --concurrent 4 --max-batched-tokens 2048`。普通组省略草稿选项，另三组设置 `PERFUSE_GLM5_MTP_FP8=0`，分别加 `--draft "$NEXTN_DIR" --mtp N`，N 为 1、2、3。每档使用相同程序，单请求贪心、关闭思考，每条输出 128 token。按上文的 `solo` 命令分别跑两个用例，改为 `--runs 3`。表中列出预热一次后三次解码速度中位数，以及各用例的 `/health` 计数增量换算的接受率（含预热）。

| 每轮草稿数 | 短对话 tok/s | 接受率 | 代码生成 tok/s | 接受率 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 20.204 | — | 20.204 | — |
| 1 | 23.507 | 72.6% | 26.396 | 93.8% |
| 2 | 22.153 | 54.5% | 29.692 | 90.0% |
| 3 | 19.205 | 40.4% | 30.052 | 81.8% |

普通组加载后剩余 14,258 MiB 显存，映射 15,120 MiB 系统内存。NextN 组分别为 6,470 MiB 和 21,600 MiB。两项短基准输出摘要相同，另五条各 64 token 的贪心请求逐 token 相同。

8,281 token 长文均找回口令，但两次独立启动的双草稿服务在第 23 个输出 token 分别选择了 “systems” 和 “engines”。复测时在同一服务上用 `temperature=1, top_k=1` 绕过投机，草稿计数不变，48 个输出 token 与双草稿全部一致。普通解码在不同运行配置下也出现过这两种续写。尚未确认跨进程差异的原因。

### NextN 自动宽度与 FP8 专家

在同一台 8060S 上复测，保持 32K 共享预算、单请求贪心、关闭思考。每项预热 1 次，再测 3 次各 128 token，表中为解码中位数。两个用例都只有一条固定提示，不能据此推断所有对话或代码的表现。

| 配置 | 短对话 tok/s | 代码生成 tok/s | 短对话 GB/token 估算 | 代码 GB/token 估算 |
| --- | ---: | ---: | ---: | ---: |
| 普通解码 | 20.20 | 20.18 | 8.85 | 8.86 |
| 原 auto，BF16 | 19.02 | 30.03 | 8.75 | 5.63 |
| 新 auto，BF16 | 23.25 | 29.42 | 7.25 | 5.75 |
| 新 auto，FP8 | 23.57 | 29.24 | 7.14 | 5.78 |
| 固定 3，FP8 | 19.76 | 31.01 | 8.33 | 5.42 |
| 固定 4，FP8（独立测试版） | 17.64 | 31.38 | 9.32 | 5.36 |

原调度器根据每轮接受的草稿数调节宽度，短对话和代码平均每轮分别提出 2.95 和 2.97 个草稿。新策略仅对 GLM NextN 生效。以 75% 为初值，按 1/8 权重更新最近每轮的接受比例，低于 80% 选 1 个，达到 80% 选 2 个，达到 88% 选 3 个，仍受剩余 token 和 KV 预算约束。这两个阈值是实验取值。BF16 复测的平均宽度分别为 1.13 和 2.04。显式 `--mtp N` 仍可固定宽度。

以下命令复现 32K 基准，默认启用 FP8 草稿专家和自动宽度。设置 `PERFUSE_GLM5_MTP_FP8=0` 可测 BF16，移除 `--draft` 可测普通解码。日常使用省略 `--kv-cache-tokens` 即可得到默认 256K 共享预算。

```sh
build/perfuse serve --model "glm-5.3-flash=$MODEL" \
  --draft "$NEXTN_DIR" --kv-cache-tokens 32K
```

FP8 仅覆盖草稿层的 288 个路由专家和 1 个共享专家。每个输出通道使用最大绝对值除以 448 的 FP32 缩放因子，零行取 1。GEMV 读取 E4M3 权重，用 FP32 累加，无需单独的校准集或 FP8 文件。主模型、共享输出头及草稿层的其余计算未改。加载后可用显存从 BF16 的 6,470 MiB 提升至 6,920 MiB，系统映射从 21,600 MiB 降至 15,120 MiB。

**默认 256K 上下文验证**。启用 NextN，使用默认 FP8 专家和自动宽度，重放上文的单路 262,030 token 输入，缓存命中为零。首 token 用时 604.6 秒（433.4 tok/s），输出 10 token，正确找回文档中间的口令。共 4 轮，提出 6 个草稿，接受 5 个。随后同一服务的短请求正常。每 0.5 秒采样一次，显存最高 94.22 GiB。

此前 12 层 MLA 同批扩容时，在约 224K 处因新旧缓存同时占用显存而失败。现在长序列按层错开扩容。上述结果来自一次单路检索，尚未验证 FP8 MTP 的 512K 上下文或多路长文满载。

带宽来自 Linux AMDGPU `gpu_metrics` v3.0 的整机 DRAM 读写采样。每 100 ms 读取一次，取各正式轮次首 token 后 1.25 秒至结束前 0.15 秒内的读写和中位数，再除以解码吞吐。16 位读数会回绕，512 MiB 连续读取测试在 80、158、211 GB/s 时分别显示约 12、22、9 GB/s。根据该测试及主模型短上下文每步约 8.50 GB 活跃权重，这几组稳态读数按两次回绕估算，写入不修正。数值包含系统其他流量和滤波误差，不能当作精确的 GPU 硬件计数。

另用 HIP 事件分段计时代码生成。每组单独抓取连续 11 轮，丢弃首轮，取其余 10 轮的分段中位数。下表单位均为 ms/轮。草稿总耗时包含前端、专家和共享输出头，整轮另含验收、缓存更新和回滚。各项中位数不要求相加恰好等于整轮。

| 计算阶段 | FP8 固定 3 | FP8 固定 4 |
| --- | ---: | ---: |
| 草稿前端（输入投影、注意力和路由等） | 8.35 | 11.21 |
| 草稿专家 | 4.34 | 5.72 |
| 共享输出头和选词 | 6.61 | 8.77 |
| 草稿合计 | 19.30 | 25.69 |
| 主模型验证 | 90.97 | 104.02 |
| 整轮 | 111.46 | 130.81 |

普通解码每步约 49.5 ms。原 BF16 auto 采样的三草稿轮次中，草稿专家约 7.61 ms。每个草稿只激活 8 个路由专家和 1 个共享专家，FP8 把这部分权重读取量从 432 MiB 降至约 216 MiB，仍须执行共享输出头和主模型验证。用户可选 `--mtp 3` 提高代码生成吞吐。固定 4 的测试版将验证行数及 KDA 快照容量额外增加一行，约多占 141 MiB 显存。它对测试代码提示提升约 1.2%，对短对话降低约 10.7%，未纳入正式范围。

两项基准各组的输出摘要相同。FP8 新 auto、固定 3 和测试版固定 4 另通过五条各 64 token 的逐 token 贪心对照。未据此推断更长上下文或其他任务的输出一致性。

## Qwen4 的 FITQ 与 EXL3 同卡对照

### RTX 5070 Ti 实测

2026-12-30，驱动 595.84，同一份 SM120 发布程序与 CUDA 库。EXL3-v3 的 16 GB 版标称 2.5 bpw，配置记录均值 2.61 bpw。两档 [FITQ](../docs/models.md#qwen4-fitq-20) 均为 `2.0-dev` 快照。三份权重的位宽和输出有差异，以下比较速度和显存，未评估回答质量。

| 模式 | 权重 | 单路 23 题 | 同文本 5 题 | 长文首字 ms | 四路吞吐 | 加载后 MiB | 草稿接受率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通 | EXL3 2.5 | 205.4 | 202.6 | 745 | 546.0 | 13,738 | — |
| 普通 | FITQ 2.75 | 209.6 | 211.2 | 656 | 542.3 | 13,246 | — |
| 普通 | FITQ 1.75 | 224.4 | 221.9 | 615 | 592.6 | 8,952 | — |
| 自动 MTP | EXL3 2.5 | 427.6 | 956.9 | 755 | 649.6 | 14,258 | 56.2% |
| 自动 MTP | FITQ 2.75 | 350.3 | 596.5 | 664 | 511.8 | 14,164 | 48.0% |
| 自动 MTP | FITQ 1.75 | 381.2 | 624.5 | 621 | 588.7 | 9,862 | 48.0% |
| DFlash2 | EXL3 2.5 | 349.1 | 976.5 | 753 | 568.8 | 14,576 | 34.3% |
| DFlash2 | FITQ 2.75 | 357.8 | 968.7 | 663 | 484.9 | 14,082 | 35.4% |
| DFlash2 | FITQ 1.75 | 377.4 | 1015.5 | 621 | 549.7 | 9,790 | 34.9% |

速度单位为 token/s。两套题共 24 题，`dictate` 输出 113、113、155 个 token，单独报告。其余 23 题输入输出等长，其中 5 题的文本也完全一致，主要是复制和编辑，投机解码容易命中历史。接受率按 23 题接受与提出的草稿总数计算。长文输入 6,368 个 token。四路并发各生成 128 个 token，吞吐计入预填和排队。显存取服务就绪时整卡用量，含空载 36 MiB。

普通解码下 FITQ 2.75 和 EXL3 表现接近。重新启动服务复跑两套题，二者的 23 题汇总分别为 207.4 和 207.5 token/s。FITQ 1.75 的单路和四路速度最高。

DFlash2 下两档 FITQ 单路汇总较快，四路由 EXL3 领先。自动 MTP 下 EXL3 领先，5 道同文本题共需 108 轮验证，FITQ 2.75 和 1.75 分别需要 193 和 208 轮。固定 `--mtp 3` 后，同一组题分别需要 306、341 和 348 轮。

### 复测同卡对照

用同一个发布版程序和 CUDA 库，依次将 `MODEL` 指向各自的 Qwen4-35B-A3B 完整快照。以下配置适用于 RTX 5070 Ti 16 GiB 上的 FITQ 1.75、2.75 bpw 和 EXL3-v3 2.5 bpw。每次只运行一个服务，保持相同的分块、并发上限和 INT4 KV 池，关闭卸载和跨请求前缀复用。

```sh
build/perfuse serve --port 38082 --concurrent 4 --model "qwen4-35b-a3b=$MODEL" --no-vision \
  --offload 0 --kv-cache-dtype int4 --kv-cache-tokens 8K \
  --max-batched-tokens 512 --no-prefix-caching --mtp 0
```

上面是普通解码。测内置 MTP 时将 `--mtp 0` 替换为 `--mtp auto`，测 DFlash2 时替换为 `--draft "$DFLASH2_MODEL"`。每次切换权重或模式后重启服务，另开终端给该组合设一个唯一的 `LABEL`，例如 `fitq275-mtp`。

```sh
for suite in solo_35b solo_35b_extended; do
  perfuse bench solo --base-url http://127.0.0.1:38082 \
    --suite "benchmarks/prompts/$suite.json" --model qwen4-35b-a3b \
    --warmup 2 --runs 3 --temperature 0 --top-p 1 --seed 42 --thinking-mode off \
    --record-vram --gpu-index 0 --label "${LABEL:?}" --output "build/$LABEL-$suite.json" || exit 1
done
```

三份权重依次测完同一模式后，用 [compare_sse.py](../tools/compare_sse.py) 合并同一标签下的两套题。以普通解码为例，三个标签分别为 `exl3-none`、`fitq275-none`、`fitq175-none`。

```sh
uv run --project tools --frozen tools/compare_sse.py \
  build/exl3-none-solo_35b.json build/exl3-none-solo_35b_extended.json \
  build/fitq275-none-solo_35b.json build/fitq275-none-solo_35b_extended.json \
  build/fitq175-none-solo_35b.json build/fitq175-none-solo_35b_extended.json
```

脚本检查请求摘要、轮次、缓存命中和每题的输出稳定性。它单列长度不一致的题，分别汇总输入输出等长的题和输出文本也相同的题。每题取三轮解码时间中位数，再用各题首字后的 token 总数除以这些时间之和。相同权重的贪心输出应在三种模式下一致。另报 `long_input` 首字时间和[固定批量请求](README.md#同时提交一批任务)的整批吞吐。本表每种并发度均预热两轮，随后测五轮取中位数。投机速度还受草稿接受率影响，可通过 `/health` 的 `mtp_stats` 记录每轮请求前后的计数差。

## 35B 单路聊天

默认的 `solo-35b-v1` 套件（[solo_35b.json](prompts/solo_35b.json)）包含短问答、代码生成和 6K+ 长输入 3 题，扩展套件（[solo_35b_extended.json](prompts/solo_35b_extended.json)）补充 21 题（复制、编辑、表格、多语对话与代码）。

### 复现

将 `MODEL` 指向 `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw` 快照目录，固定零卸载（`--offload 0`）并独占 GPU 运行：

```sh
build/perfuse serve --port 8000 --model "qwen4-35b-a3b=$MODEL" \
  --kv-cache-tokens 32K --no-prefix-caching \
  --mtp --offload 0 --kv-cache-dtype fp16
```

> 若测 DFlash2，将 `--mtp` 替换为 `--draft "$DFLASH2_MODEL"`；若测可选 INT8 预填加速，追加 `--int8-prefill`。

另一终端运行流式客户端（切换引擎时保持提示集、采样、轮次与计时口径一致）：

```sh
perfuse bench solo \
  --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b \
  --warmup 1 --runs 3 --temperature 0 --top-p 1 --seed 42 \
  --thinking-mode off --output /tmp/perfuse-solo.json
```

用 `--suite benchmarks/prompts/solo_35b_extended.json` 运行扩展 21 题，`--cases short_chat,code_gen` 选择子集。`solo` 和 `long` 可使用 `--endpoint completions`、`--thinking-mode on|off|omit`、`--cache-prompt true|false|omit` 和 `--extra-body`。默认温度 0、top-p 1、种子 42、关闭思考。报告只保存摘要和指标。TTFT 从发送到首个正文或思考片段，`decode_tok_s` 使用首字后的输出，`itl_p95_ms` 为非空片段的间隔 P95。确定性可对照各轮 `output_sha256`（对 `[reasoning, content]` JSON 数组计算 SHA-256 以保留字段边界；与旧版拼接摘要不兼容，跨版本比较 `output_sha256` 或 `compare_sse.py` 的 `Same output` 需使用新版重跑基线）。可选 `--record-resources`（或 `--record-vram`）在 Linux 上通过 `nvidia-smi` 和 `/proc/meminfo` 采集整卡显存和主机可用内存，写入 `<output>.resources.json`。默认 GPU 0，每 500 ms 采样，可用 `--gpu-index` 和 `--sample-ms` 调整。该选项只观测客户端所在机器，采样间隔内的瞬时峰值可能遗漏。

### 长上下文并发

```sh
perfuse bench long --concurrency 4 --prompt-tokens 32768 --calibrate \
  --needle-depth spread --runs 3 --output benchmark/long.json
```

使用固定技术语料生成长提示。`--calibrate` 用一条短请求估计字符与 token 的比率，精确长度见每路 `prompt_tokens`。`--shared-prefix` 让多路共用文档，`--no-needle` 关闭标记回忆，默认在正文中间插入，结果见 `needle_recalled`。该专项独立于 public-v1。

### 3.0 bpw 零卸载与 Seppia

在单张 RTX 4090 上分时对照 Perfuse（`8200fc4`，3.0 bpw EXL3 零卸载）与 [Seppia 0.8.4](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.4)（`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-IQ3_XXS` 与 `UD-IQ4_XS`；该版本 Seppia 无法直接加载 5-bit EXL3）。统一 32K 共享池、单路贪心、开启 MTP、关闭思考和跨请求前缀缓存，每题预热 1 次、测 3 次取中位数。

```sh
# Seppia 对照命令（KV 分别取 int8 或 bf16）
seppia serve "$GGUF" --host 127.0.0.1 --port 8000 --model-id qwen4-35b-a3b \
  --quant "kv=$KV" --drafter mtp --max-batch 1 --ctx 32768 \
  --vision off --cache-isolation off --checkpoint-slots 0 --kv-host-budget off \
  --kv-disk off --default-effort off --temperature 0 --top-p 1
```

按顺序跑完 24 题，剔除输出长度不一致的 `dictate`，其余 **23 题**每题输入与输出 token 数在各组均相同（与 Seppia IQ4 · INT8 相比，单题相差 10 ms 内记为持平）：

| 引擎与 KV | Perfuse 预填 | 23 题全程 | 首字后 token/s | 相对 IQ4（快 / 持平 / 慢） |
| --- | --- | ---: | ---: | ---: |
| Perfuse · FP16 | 默认 | 8.560 s | 564.8 | 15 / 4 / 4 |
| Perfuse · INT4 | 默认 | 8.603 s | 562.1 | 14 / 4 / 5 |
| Perfuse · FP16 | INT8 | 8.414 s | 561.2 | 16 / 5 / 2 |
| Perfuse · INT4 | INT8 | 8.360 s | 565.6 | 17 / 3 / 3 |
| Seppia IQ3 · INT8 | — | 10.160 s | 482.3 | — |
| Seppia IQ4 · INT8 | — | 9.302 s | 517.0 | — |

同轮中默认 3 题细分（每格为 **首字 ms / 首字后 tok/s / 全程 ms**，末列为三题片段间隔 P95 ms）：

| 引擎 · KV · 预填 | 短问答 62 → 128 | 代码 94 → 256 | 长文 6,368 → 192 | 片段间隔 P95 |
| --- | ---: | ---: | ---: | ---: |
| Perfuse · FP16 · 默认 | 17.7 / 374.4 / 356.9 | 19.7 / 672.5 / 398.9 | 412.3 / 667.6 / 699.7 | 5.64 / 7.09 / 7.72 |
| Perfuse · INT4 · 默认 | 17.8 / 388.7 / 344.5 | 19.8 / 576.0 / 462.4 | 414.8 / 557.6 / 758.6 | 5.74 / 7.06 / 7.81 |
| Perfuse · FP16 · INT8 | 17.6 / 376.2 / 355.2 | 19.7 / 671.2 / 399.5 | 300.7 / 580.4 / 629.8 | 5.63 / 7.11 / 7.76 |
| Perfuse · INT4 · INT8 | 17.7 / 390.9 / 342.7 | 19.7 / 575.4 / 462.9 | 302.3 / 656.5 / 592.9 | 5.64 / 7.06 / 7.81 |
| Seppia IQ3 · INT8 | 28.0 / 354.7 / 386.1 | 43.3 / 509.7 / 543.6 | 400.0 / 587.7 / 724.9 | 6.45 / 8.62 / 9.09 |
| Seppia IQ4 · INT8 | 23.0 / 384.6 / 353.3 | 34.9 / 590.8 / 466.5 | 319.5 / 578.6 / 649.6 | 6.76 / 8.18 / 8.79 |

- **换序复测稳定性**：按 `IQ4 → INT8 → 默认 → 默认 → INT8 → IQ4` 独立重启、每题测 5 轮，23 题总耗时依次为 `9.313 / 8.427 / 8.563 / 8.561 / 8.420 / 9.319 s`；31,272 token 输入（128 输出）首字中位数依次为 `1.535 / 1.488 / 2.071 / 2.073 / 1.491 / 1.537 s`。
- **说明**：不同量化权重（EXL3 3-bit vs IQ3 3.52-bit / IQ4 4.33-bit）、KV 精度和提案策略会改变具体生成文本与草稿接受率；上述数据反映各配置下的端到端实测表现。

### 长输入单独测试

基于 `long_input` 模板调整分片数，固定生成 128 token、关闭前缀复用（每格为 **首字 ms / 全程 ms**，Perfuse 为未开 `--int8-prefill` 的默认预填基线 `74e59e5`）：

| 分片数 | 输入 token | Perfuse FP16 | Perfuse INT4 | IQ3 INT8 | IQ4 INT8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 944 | 66.2 / 229.3 | 66.5 / 236.0 | 100.4 / 333.7 | 77.1 / 287.7 |
| 18 | 1,912 | 123.3 / 297.4 | 123.5 / 291.8 | 141.8 / 356.3 | 110.3 / 313.1 |
| 32 | 3,269 | 218.2 / 412.9 | 218.6 / 417.9 | 214.1 / 438.1 | 171.4 / 377.4 |
| 64 | 6,368 | 427.8 / 607.3 | 427.1 / 666.1 | 399.9 / 615.5 | 320.3 / 544.8 |
| 97 | 9,562 | 638.7 / 837.0 | 638.7 / 847.6 | 595.5 / 809.4 | 480.2 / 697.8 |
| 160 | 15,726 | 1064.4 / 1271.4 | 1065.8 / 1256.9 | 937.9 / 1158.5 | 763.8 / 961.1 |
| 247 | 24,230 | 1665.5 / 1868.9 | 1665.4 / 1864.3 | 1442.1 / 1660.8 | 1183.3 / 1388.0 |
| 319 | 31,272 | 2189.8 / 2383.5 | 2185.6 / 2398.5 | 1866.2 / 2087.3 | 1535.6 / 1750.8 |

> 开启 `--int8-prefill` 后，31,272 token 输入的首字中位数由 `2.07 s` 降至 `1.49 s`，略快于 Seppia IQ4（`1.54 s`）。

### 多轮前缀复用

**连续追问**（Exact-End 直接续接）：Perfuse 恢复默认前缀缓存（去掉 `--no-prefix-caching`），Seppia 启用 `--cache-isolation global`。分别在 6.3K / 15.7K / 31.2K 上下文中各执行 3 组四轮对话（每轮提取头部不同字段，最多输出 12 token），下表为第 2～4 轮共 9 次追问的 **首字 ms / 全程 ms** 中位数，各组 36 次回答全部正确：

| 引擎与 KV | 6.3K 上下文 | 15.7K 上下文 | 31.2K 上下文 |
| --- | ---: | ---: | ---: |
| Perfuse · FP16 | 16.5 / 22.7 | 17.4 / 23.6 | 18.5 / 24.8 |
| Perfuse · INT4 | 17.1 / 23.2 | 17.9 / 24.4 | 19.0 / 25.4 |
| Seppia IQ3 · INT8 | 32.6 / 41.0 | 34.2 / 42.5 | 34.7 / 42.8 |
| Seppia IQ4 · INT8 | 27.1 / 34.9 | 28.8 / 37.3 | 29.2 / 36.9 |

**重复与改尾**（6,368 输入 → 192 输出，仅修改末尾查询条件，交替发送 B / A 各 3 次；每格为 **首字 ms / 生成 tok/s / 全程 ms**）：

| 引擎与 KV | 重复 A | 改尾 B | 改回 A |
| --- | ---: | ---: | ---: |
| Perfuse · FP16 | 29.6 / 649.0 / 323.9 | 29.5 / 543.8 / 380.7 | 29.5 / 652.0 / 322.5 |
| Perfuse · INT4 | 29.6 / 552.9 / 375.0 | 29.5 / 488.3 / 420.7 | 29.6 / 552.5 / 375.3 |
| Seppia IQ3 · INT8 | 18.2 / 583.0 / 346.0 | 400.3 / 491.9 / 788.6 | 400.1 / 582.4 / 728.1 |
| Seppia IQ4 · INT8 | 15.1 / 601.4 / 332.7 | 320.6 / 515.8 / 690.9 | 320.5 / 600.6 / 638.5 |

> 改尾场景中 Perfuse 复用前 6,144 token，首字保持在 ~30 ms；该配置下的 Seppia 未命中前缀，需完整重算。

### 双模型同驻

RTX 4090（物理 24,564 MiB，预先模拟约 2,305 MiB 桌面占用），3.0 bpw 零卸载 + 256K 共享池 + INT4 KV + MTP + 原图视觉 + Cohere Q5_K 同驻（`8200fc4`，开启 `--int8-prefill`）：

- 262,128 token 长文首次取回首字 **13.49 s**，原样重复与改尾追问分别为 **131.4 ms** / **129.9 ms**；
- 在长文及两次 3840×2160 原图表格读取期间并行插入 11 秒语音转写，全部通过；
- 每 100 ms 采样整卡显存峰值 **24,006 MiB**（含预占）。

### 35B 回答质量抽样

在 32K 单模型配置下抽测 240 道中英文选择题（[MMLU](https://huggingface.co/datasets/cais/mmlu) 8 科 + [C-Eval](https://huggingface.co/datasets/ceval/ceval-exam) 8 科各前 15 题）。下表为 **答对数 / 格式错误数**（分母 240，附带解释计格式错）：

| 引擎与 KV | 严格聊天（单字母） | 5-shot 聊天（单字母） | 原始续写（首字符） | 单模型显存峰值（含桌面） |
| --- | ---: | ---: | ---: | ---: |
| Perfuse · FP16（`--int8-prefill`） | 110 / 98 | 163 / — | 185 / — | 18,043 MiB |
| Perfuse · INT4（`--int8-prefill`） | 119 / 86 | 163 / — | 183 / — | 17,565 MiB |
| Seppia IQ3 · INT8 | 147 / 58 | 161 / — | 173 / 30 | 18,849 MiB |
| Seppia IQ4 · INT8 | 151 / 52 | 167 / — | 169 / 26 | 22,017 MiB |

> 该抽样仅用于对比格式遵循与不同量化权重的输出差异，非标准榜单评测。

## 语音转写

使用 `perfuse bench asr` 测试 `/v1/audio/transcriptions`（输入单声道 16 kHz PCM16 WAV）。使用已启用[文件转写](../docs/speech.md#语音转写)的服务。

```sh
perfuse bench asr --base-url http://127.0.0.1:8000 \
  --model cohere-transcribe-2.0 --warmup 2 --runs 7 "$WAV_FILE" > /tmp/transcription.json
```

计时覆盖每个新连接的完整 HTTP 往返（建连、上传到收到完整响应体），报告仅输出耗时与 SHA-256 哈希，不落盘原始音频和正文。

### 同权重对照

RTX 4090、CUDA 13，均使用 `cstr/cohere-transcribe-2.0-GGUF`（`2965d845`）Q5_K、`language=auto`、`clean` 模式。Perfuse 同进程常驻 35B（`--kv-cache-tokens 2K --context 2K --max-batched-tokens 128`）+ Cohere ASR；对照组由单独启动的 CrispASR CUDA 服务提供转写：

```sh
CRISPASR_COHERE_V2_BATCH=1 CRISPASR_COHERE_V2_ENC_FLASH=1 \
  crispasr --server --host 127.0.0.1 --port 8001 -m "$ASR_MODEL" \
  -t 8 -l auto --transcript-mode clean -nt
```

基于[公开 JFK 样例](https://github.com/CrispStrobe/CrispASR/blob/cb395894c68ad1feb2cb04eacaba71102aeae615/samples/jfk.wav)截取/拼接的 1～35 秒测试（预热 2 次、测 7 次，**中位数 / P95 ms**，六组转写文本完全一致）：

| 音频时长 | Perfuse | CrispASR | 加速比 |
| --- | ---: | ---: | ---: |
| 1 秒 | 12.12 / 12.13 | 43.76 / 44.97 | 3.61× |
| 3 秒 | 16.80 / 16.84 | 75.17 / 82.64 | 4.47× |
| 6 秒 | 21.36 / 21.38 | 120.56 / 126.88 | 5.64× |
| 11 秒 | 32.40 / 32.41 | 155.44 / 158.58 | 4.80× |
| 22 秒 | 63.96 / 64.00 | 273.40 / 279.21 | 4.27× |
| 35 秒 | 94.84 / 94.88 | 367.83 / 377.03 | 3.88× |

### 公开语料与质量

从 [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data)（CC BY 4.0）的 `cmn_hans_cn` 与 `en_us` 各取前 100 段（总计 2,058.72 秒），交替发送各测 3 次取中位数。200 段中 Perfuse 全部更快（总中位耗时 **7.63 s** vs **32.84 s**，**4.30×**），195/200 段逐字一致：

| 语种 | Perfuse 中位数 | CrispASR 中位数 | Perfuse 错误率 | CrispASR 错误率 |
| --- | ---: | ---: | ---: | ---: |
| 普通话 | 38.95 ms | 168.70 ms | 字错率 222 / 3502 | 字错率 222 / 3502 |
| 英语 | 32.07 ms | 148.15 ms | 词错率 65 / 2136 | 词错率 66 / 2136 |

### 并发与显存

- **聊天与转写并发**：在 35B 生成 160 token 流式回答期间（310 ms 时）插入 11 秒转写，3 轮中位数对比（Perfuse / 独立 CrispASR）：转写耗时 **42.1 ms** / 358.7 ms，聊天全程 **1,168.3 ms** / 1,210.7 ms，聊天最大片段间隔 **11.0 ms** / 9.4 ms。
- **并发显存峰值**：35 秒转写与同一聊天重叠运行时，每 5 ms 采样整卡峰值 **23,744 MiB** / 24,305 MiB（含 2,714 MiB 空闲基线），退出后完全释放。
