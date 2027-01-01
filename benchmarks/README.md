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
