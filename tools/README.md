# 离线工具

Python 用于独立验证和权重转换，运行 Perfuse 和内置基准无需 Python。开发工具共用一个 [uv 项目](pyproject.toml)，避免脚本在不同依赖版本下给出不可比的结果。

- [HTTP 验收](../benchmarks/README.md#推理正确性验收) 验证客户端可见的行为。
- [离线评分](../app/score/README.md) 区分模型数值变化与采样分歧。[Qwen4 对照](../benchmarks/mtp.md#数值对齐) 使用官方 ExLlamaV3 发布包，GPU 依赖只在 `reference` 中安装。
- [X-ASR 转换](pack_xasr.py) 从官方 ONNX 提取权重，推理环境无需 ONNX Runtime。

日常检查与 [CI](../.github/workflows/ci.yml) 共用锁文件。在此目录运行 `uv run --frozen python -m unittest discover`。
