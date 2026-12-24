This is a Blood package (`package.blood` + `.blood` files).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).
Architecture principle: keep Blood as a pure, zero-leak control plane (using `service`/`layer` and `linear` types), isolate FFI in backend leaf packages at a coarse step-execution boundary with tensors/KV/sampling resident on GPU, and compose custom operators inside the backend rather than crossing FFI per op.
