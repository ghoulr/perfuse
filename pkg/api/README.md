# 接入模型的文本协议

已有的 Qwen3、Qwen3-VL、Qwen4 和 GLM-5.3 服务继续调用 `api.serve_on_signals`。它根据模型能力选择内置模板和输出解析器，分词使用共享的 BPE 分段缓存。

新模型可在应用装配处提供三个 Blood layer，再调用 `api.serve_with_adapters`。例如，使用自己的提示模板，同时复用 BPE 和普通文本输出。

```blood
let cache = tokenizer.TokenCache.new()
defer cache.release()
provide { tokenizer.Encoding.CachedBpe(tok, cache), MyPrompt, api.OutputCodec.Text } {
    api.serve_with_adapters(move model, tok.vocab, move signals, options)?
}
```

- `tokenizer.Encoding.append` 将一个片段编码并追加到已有的 token 数组。控制片段可以启用特殊 token 匹配，用户数据应关闭匹配。自定义分词器可用 `tokenizer.Vocabulary.from_pieces` 提供按 token ID 排列的原始字节和特殊 token 信息。解码器和文法索引共用这份词表。
- `api.PromptFormatter.format` 接收聊天请求及启用的工具定义，返回 token 和可复用前缀的结束偏移。统一读取 `request.part_messages`，保留图文顺序、思考内容和工具历史。按顺序处理 `parts` 中的 `.Text` 和 `.Image`，只有后者可以插入图片控制标记。图片展开后，服务端会修正前缀偏移。自定义模板可按消息中从零开始的 `break_after` 内容块下标，在渲染对应块后将当前 token 数写入 `EncodedChat.breakpoints`，按渲染顺序递增。保留 `prefix_hints` 存放自动检查点建议。使用 Qwen3 模板和自定义分词器时，实现 `Encoding.token_width` 可定位连续文本中间的断点。
- `api.OutputCodec` 同时负责输出约束和增量解析。`start` 为每个请求创建状态，`push` 处理每个 token，`finish` 在生成结束时清空缓冲。默认实现支持 UTF-8 和 JSON 约束。自定义时可用 `api.OutputState.new()` 创建状态，使用 `phase`、`buffer` 和 `decoder` 跨 token 保存进度。启用工具需要模板和输出层同时声明 `supports_tools()`，强制调用还需要实现对应的 `compile`。

普通补全直接调用分词器，输出仍经过同一个 codec，`StreamOptions.is_chat` 为 `false`。流式和非流式响应共用解析逻辑。三个服务均可跨线程共享，单个请求的解析进度应存放在 `OutputState`。

[回环测试](src/adapters_tests.blood) 展示了反序字节分词器、按角色分行的模板和以竖线分隔思考内容的解析器。运行 `blood test -k 'independent language'` 即可在 CPU 上验证两个 HTTP 入口。

## 任务装配

`host.blood` 统一注册路由、列出模型、检查健康状态并关闭服务。纯语音入口 `serve_speech` 的 `needs` 不含 `ModelRunner` 或语言适配器。文件转写和实时转写各自按需创建队列和工作线程。

`serve_embeddings` 在没有生成引擎时持有独立的向量模型，同一时刻处理一个向量请求。启用生成后，`EmbeddingEndpoint` 交给生成引擎所在的线程，HTTP 工作线程只持有编解码器。新增任务时要同时更新部署组合契约和实际路由测试。
