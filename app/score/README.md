# 固定前缀的离线数值对比

用相同的 token ID 序列，比较两套权重、内核或推理实现的单路文本解码。两边必须使用相同词表及 ID 映射。工具会核对词表大小和整段 ID，映射语义由调用者确认。每次只加载一个模型，无需启动服务。

从仓库根目录按[构建说明](../../README.md#构建)编好 CUDA 后端，准备两个模型快照目录。以下示例对每个位置保留全词表分布。

```sh
set -e
mkdir -p build
blood build score.main -o build/score --release
export LD_LIBRARY_PATH="$PWD/pkg/backend_cuda/csrc/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ids='[151643,9707,11,1879,525,498,30]'
build/score "$REFERENCE_MODEL" "$ids" > build/ref.bin
build/score "$CANDIDATE_MODEL" "$ids" > build/candidate.bin
python3 benchmarks/compare_logits.py build/ref.bin build/candidate.bin
```

比较两个内核构建时，在对应目录分别导出，使用同一模型和同一组 ID。每个位置都会同步复制一行 logits 到主机，适合短序列精度检查。该流程只覆盖普通单 token 步，不覆盖长预填、投机解码和并发。

## 评分和失败条件

输入至少两个非负整数。给定 `[a,b,c]`，位置 1 用 `[a]` 预测 `b`，位置 2 用 `[a,b]` 预测 `c`。每次只追加一个指定 token，复用已有 KV，遇到 EOS 继续。不会自动添加特殊 token。采样无惩罚、无掩码，贪心结果仅用于校验。

比较器用 Python 标准库在完整词表上做温度 1 的 log-softmax，输出 JSON。每行给出位置、目标 ID、两边目标的自然对数概率、top‑1 ID 和 `KL(参考 ‖ 候选)`（nat）。最大值并列时统一取最小 ID。汇总包括 `mean_kl`、`max_kl` 和 `top1_agreement`（匹配比例）。

默认只报告差异。传入 `--max-kl 0.01 --min-top1 0.95` 时，任何位置 KL 大于 0.01 或整体匹配率低于 95% 都会在输出报告后返回 1。阈值仅作示例。输入不匹配、缺行、错位、多余数据、非有限值或采样结果不在最大值集合内也会失败并返回非零。导出失败时丢弃残缺文件。无需 GPU 的故障注入自测可运行 `python3 benchmarks/test_compare_logits.py`。

## 与其他实现交换数据

标准输出首行为 UTF-8 JSON，例如 `{"tokens":[1,2,3],"vocab_size":4,"dtype":"bf16"}`，以换行结束。随后按位置 1 至 N−1 紧密排列小端二进制行。每行以两个 uint32（目标位置、贪心 token ID）开头，随后按 ID 顺序写入 `vocab_size` 个原始 logits。Qwen4 和 EXL3 导出 `fp16`，普通稠密模型导出 `bf16`。外部实现也可以提供 `fp32`。日志走标准错误。
