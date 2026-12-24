This is a Blood package (`package.blood` + `.blood` files).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).
Architecture principle: keep Blood as a pure, zero-leak control plane (using `service`/`layer` and `linear` types); decouple CPU and GPU with fully asynchronous execution and keep token generation, sampling, KV cache, and media decode/preprocessing resident on GPU to minimize host-device transfers; isolate FFI in backend leaf packages at a coarse async boundary and stabilize the full engine framework before deep kernel micro-optimization.
