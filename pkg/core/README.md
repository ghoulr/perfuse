# 新模型接入契约

复用已有执行语义的新模型只需在装配处注册模型适配器、执行后端和语言协议。新增能力时，先给出旧接口无法表达的行为和失败用例，再扩展对应的公共类型。

## 从检查到执行

1. 在 `core.ModelRunner.inspect_model` 读取并校验权重格式，返回带 `architecture: .Some(core.ArchSpec { ... })` 的 `core.ModelMeta`。省略声明时按已解析的模型元数据选择内置适配器。显式声明的模型自行解释权重元数据，模型名仅用于展示和路由。改变权重或精度时重新检查模型。
2. 只声明后端能兑现的能力。跨批大小和分块复用前缀需要 `prefix_stable`，循环状态另需 `.RecurrentAnchor` 和对应检查点。模型支持 INT4、支持分层和请求选择 INT4 三者同时满足，才能在主机上放置活跃 KV 页。规划器和加载器都检查这条规则。
3. `supports_lora` 表示底座可以加载适配器。`Speculation.supports_adapters` 单独决定提议器能否验证带适配器的请求。文法只约束对应行，其他就绪行仍可进入显式验证。提议器的实际宽度和批量限制由加载后的 `core.Speculation` 描述。
4. 仅在支持当前向量协议和归一化输出时声明 `supports_pooling`。调用 `core.validate_pooling_model` 检查准入。内置 Qwen 适配器只授权未量化、未启用 FP8 且隐藏维度为 2048 的 Qwen3-VL。复用语言协议或拥有视觉元数据本身不会授权向量模式或 LoRA。
5. 内置模型通过 `WeightLoader` 向原生后端提交权重。GLM 的输入校验、NextN 加载和架构声明集中在 `glm5.blood`。`ArchSpec.resident_kv_default` 为按需驻留的 KV 提供默认预算，`ExternalMtp` 声明外置草稿的宽度上限。启动入口通过能力选择参数，调度器只读取加载后的执行约束。
6. 通过 `core.ModelRunner.load_model` 返回线性 `LoadedModel`，按实际设备能力提供异步提交和收集操作。自定义文本协议的接线见 [API 说明](../api/README.md)。

## 机器检查的边界

[KV 规划包](../kvplan/package.blood) 没有依赖，声明 `caps: []`。它的输入只有容量、页大小、前缀复用许可和已验证的存储方式，不能读取 `core.ModelMeta`。反向依赖 core 会形成包环。`requires` 和 `ensures` 在执行时检查容量关系。core 保留既有的规划入口和错误类型。

运行以下命令可在 CPU 上复现 CI 的契约检查。

```sh
BLOOD_NO_VERDICT_CACHE=1 blood --frozen test --tag architecture
```

[架构契约](../engine/src/architecture_contract_tests.blood) 用 `verify.spec` 穷举两种模型身份、FP8、前缀稳定性、文法、LoRA 和带适配器验证能力的 64 种组合。`conform` 从启动规划到实际调度和请求完成逐条回放，检查主机容量、前缀开关、验证成员、适配器、掩码和输出。`verify.breaks` 要求五种错误都造成可观测的行为偏差，单纯的启动失败不能通过变异检查。另有准入反例和热槽边界用例。CI 还会运行其余 Blood 测试。

接入新执行语义时，把相关能力作为独立变量加入契约，并提供能使契约失败的变异。这里使用确定性的 CPU 后端，覆盖有限状态和既定请求形状。设备数值稳定性、实际显存和吞吐需要后端单独验收。
