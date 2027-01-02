# 性能基准与正确性验收

先确认输出可比，再看速度。权重、模板、采样或输出长度发生变化时，吞吐差异无法单独归因于引擎。

## 推理正确性验收

| 问题 | 证据 |
| --- | --- |
| 相同请求能否稳定复现 | [HTTP 对照](../tools/verify.py) 比较冷、热缓存及不同构建的 token 序列 |
| 组合功能是否生效 | [多模态验收](../tools/parity.py) 检查适配器隔离、图像、文法和投机活动 |
| 数值变化来自哪里 | [离线评分](../app/score/README.md) 固定输入前缀，避免早期采样分歧改变后续输入 |

## 公开数据性能基线 public-v1

独占 GPU，启用视觉和前缀缓存，不加载语音权重。固定模型、数据、并发和生成上限。分别报告首字延迟和总输出吞吐，避免均值掩盖不同负载的差异。

| 数据与来源 | 固定输入，每组 64 条 | 观察重点 |
|---|---|---|
| [ShareGPT Vicuna](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) | 取英文清洗版首轮用户问题，保留 32–8192 字符，去重后按 SHA-256 排序取前 64 条 | 长短混合、自然停止、尾延迟 |
| [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci) | 将测试集等分为 64 段，各取开头 4096 个字符，加统一续写指令 | 连续文本预填和生成。固定的是字符数，按用量报告实际 token 数 |
| [AlinCiocan 的 Fable 5 Claude Code Traces](https://huggingface.co/datasets/AlinCiocan/fable-5-claude-code-traces)（CC BY 4.0） | 按文件名选前 16 个合格公开会话，按轮次交错回放每个会话的 4 个递增历史前缀 | 多轮长输入、前缀缓存与工具上下文 |

[公开数据源](../pkg/bench/src/sources.blood) 固定版本与摘要。公开语料可能残留敏感内容，建议在本地测试。

## 同时提交一批任务

同时放行相同请求可以观察调度竞争。看整批完成时间时也要核对最后一条请求的首字时间和生成长度，区分排队延迟与长输出。

## 纯文本前缀压力测试

两组使用相同长前缀和后续问题，其中一组先引入短请求制造缓存压力。每次只生成一个 token，尽量隔离预填和缓存恢复成本。

## 实验索引

- [GLM、Qwen4 与语音实测](results.md)
- [Qwen4 MTP 专项对照](mtp.md)
- [单卡调度与显存实验](experiments.md)

历史结果只适用于记录中的权重、硬件和负载。当前参数见 `perfuse bench --help`。

## GLM-5.3-Flash 在 Radeon 8060S 上的表现

[按实际成本选择草稿宽度](glm53-nextn.md#按实际成本选择草稿宽度)记录 GLM 与 Qwen4 的交错对照、分段耗时和缓存压力测试。[NextN 随机采样与多行验证](glm53-nextn.md)记录 Kyojin 源码审计、投机验收和前缀复用。[冷预填与解码实测](glm53-kernels.md)记录 MoE、EXL3 和稀疏注意力优化后的整模对照。[前缀复用实测](glm53-prefix.md)记录分页和检查点恢复的效果。此前的[第一轮审计](glm53-audit.md)和[第二轮审计](glm53-prefill-audit.md)分别覆盖默认采样与 NextN、逐层专家负载与 256K 分块耗时。

### 按模型默认配置测试

用 `solo` 和 `long` 的 `--model-defaults` 让服务决定采样、种子和思考模式。先核对启动日志中的配置。测冷预填时给服务加 `--no-prefix-caching`，测缓存复用时保留默认设置，检查各次请求的命中长度。以下命令在项目根目录运行。

```sh
perfuse bench solo --model glm-5.3-flash --model-defaults \
  --cases short_chat,code_gen --warmup 1 --runs 3 --tokens 64 --output build/glm-default-solo.json
perfuse bench long --model glm-5.3-flash --model-defaults \
  --concurrency 1 --prompt-tokens 8192 --chars-per-token 6.02 --calibrate \
  --tokens 1024 --output build/glm-default-long.json
```

此模式覆盖预热、校准和正式请求，不能同时传 `--temperature`、`--top-p`、`--seed`、`--thinking-mode on|off` 或 `--extra-body`。长文生成仍用固定的本地种子，实际输入长度看 `prompt_tokens`。长文预热和正式请求超时为 1800 秒。报告在 `solo` 的每个用例和 `long` 的根对象记录 `model_defaults`。首个非空思考片段计入首 token 计时，口令检索只检查最终正文。省略该选项保留原有基准行为。
