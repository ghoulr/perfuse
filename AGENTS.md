This is a Blood package (`package.blood` + `.blood` files).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).
在 T3 Code 中并行开发时，始终使用 `t3-parallel` skill。每个开发任务使用独立的顶层线程和 worktree，禁止多个 subagent 在同一 worktree 中并行修改代码。由主线程统一验收和集成。
Architecture principle: keep Blood as a pure, zero-leak control plane (using `service`/`layer` and `linear` types); decouple CPU and GPU with fully asynchronous execution and keep token generation, sampling, KV cache, and media decode/preprocessing resident on GPU to minimize host-device transfers; isolate FFI in backend leaf packages at a coarse async boundary and stabilize the full engine framework before deep kernel micro-optimization.
