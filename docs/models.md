# 模型与权重

## Qwen4 EXL3

图文聊天可从[快速开始](../README.md#启动聊天服务)的 3.0 bpw 快照开始。完整快照需包含独立的 `ngram_embedding.safetensors`。只处理文本时，关闭视觉可以把显存留给上下文。

## Qwen4 FITQ 2.0

支持 Morrowmake 的 [1.75 bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw) 和 [2.75 bpw](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw) 完整快照。低位宽能减少 GPU 权重占用，但原始 BF16 Engram 表仍需约 38 GiB 磁盘空间。选择位宽时请同时评估长回答质量和[显存占用](../benchmarks/results.md#qwen4-的-fitq-与-exl3-同卡对照)。

## Qwen3-VL 与 LoRA

多个任务共享一个底座时，LoRA 可以省去重复加载基础权重的开销。请求使用 `底座ID:适配器名`。不同适配器会改变隐藏状态，即便输入相同，也不能混用前缀缓存。

## 图文向量

[Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) 将文本和图片映射到同一向量空间，适合跨模态检索。支持 2048 维和 512 维。建库和查询须使用同一模型、维度和输入约定。切换模型后应重新生成索引向量。

## GLM-5.3-Flash

[Mia EXL3 2.5 bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw) 支持文本聊天和工具调用。已在 Radeon 8060S、128 GiB 统一内存上验证。默认最多 4 路共享 256K token 的 FP16 缓存，每页 16 个 token。无草稿时默认跨请求复用前缀，可用 `--no-prefix-caching` 关闭。NextN 和 ngram 使用连续缓存，不跨请求复用前缀。主快照不含 NextN，启用 NextN 需另备[官方草稿层](../benchmarks/results.md#智谱-nextn-草稿层的-bf16-基准)。
