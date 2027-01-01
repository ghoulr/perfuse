# 语音服务

## 语音转写

已有完整录音时选 `transcribe`。接口接收单声道 16 kHz PCM16 WAV，返回整段文本。只加载语音模型即可独立提供服务，无需为聊天预留显存。

## 实时转写（WebSocket）

需要边说边显示字幕时选 `realtime`。会话通过 `session.update` 绑定实时模型，输入为单声道 24 kHz PCM16 裸音频。文件与实时接口的采样率和封装不同，不能直接复用同一份字节流。

连续对话可用自动断句。按住说话更适合手动提交。启用 `live_preview` 后，草稿可能随上下文修订，客户端应按 `item_id` 替换整段预览，只保存最终的 `completed` 文本。

## 预览与定稿

低延迟预览和完整录音转写可以分别选模型。例如用 [X-ASR](https://huggingface.co/GilgameshWind/X-ASR-zh-en) 在 CPU 上预览，提交后由 GPU 上的 Cohere 定稿。服务端用 [final](configuration.md#四种任务共用一个端口) 指定定稿模型，省略时由实时模型完成。客户端始终只选择实时模型。

[X-ASR 权重转换](../tools/pack_xasr.py) · [语音基准](../benchmarks/results.md#语音转写)
