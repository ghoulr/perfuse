# 部署配置

CLI 和 YAML 描述同一份部署。临时运行用 CLI，长期部署用 YAML，单次实验可用 CLI 覆盖对应字段。用 `perfuse check` 检查配置和引用，设备和权重在启动时验证。

## 作用域与名称

服务共享监听地址，各模型独立设置上下文、精度和显存预算。CLI 中每个 `--model ID=PATH` 开始一个模型块，服务参数放在首个模型块之前。相对路径以启动目录为准。

客户端通过模型 ID 选择服务。显式指定 ID 可以在迁移权重目录后保持请求不变。名称区分大小写，保留上游的 `组织/模型` 写法。LoRA 使用 `底座ID:适配器名`，避免不同底座的同名适配器冲突。未注册的名称会报错。

## 四种任务共用一个端口

每个任务最多加载一个模型。下面的生成模型发布了 `Qwen/Qwen3-VL-4B-Instruct:OCR`。语音客户端选择 `Live`，由服务端决定用 `File` 定稿。

```yaml
server:
  host: 127.0.0.1
  port: 8000
  concurrent: 12
  max-queue: 64
models:
  Qwen/Qwen3-VL-4B-Instruct:
    path: /models/Qwen3-VL-4B-Instruct
    precision: fp8
    context: 8K
    draft: /models/draft
    lora:
      OCR: /models/ocr
      Caption: /models/caption
  Qwen/Qwen3-VL-Embedding-2B:
    path: /models/embedding
    task: embed
    context: 4K
  File:
    path: /models/cohere.gguf
    task: transcribe
  Live:
    path: /models/xasr-160-fp16
    task: realtime
    device: cpu
    final: File
```

## 默认生成参数

每个字段按 **请求 > 模型的 `generation_config.json` > 引擎默认值** 取值。缺失或 `null` 继承下一层，显式 `0` 生效。这样模型可以保留推荐的采样策略，客户端也能单独控制实验条件。

[部署解析](../pkg/cli/src/deployment.blood) · [CLI 与 YAML 一致性测试](../pkg/cli/src/deployment_tests.blood)
