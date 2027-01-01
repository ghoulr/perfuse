"""Export a small assistant-only Qwen4 reference with the upstream ExLlamaV3 wheel."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
from exllamav3 import Cache, CacheLayer_quant, Config, Model, Tokenizer


TASKS = (
    "Explain how a relational database executes a join. Write a detailed tutorial with ten worked examples.",
    "Implement a Python LRU cache from scratch. Include type hints, documentation and a comprehensive test suite.",
    "请写一篇两千字的科普文章，解释潮汐的成因、周期和各地差异，给出五个具体例子。",
    "Derive the least squares estimator step by step, then solve three numerical examples and discuss residuals.",
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
if version("exllamav3") != "1.7.6+cu128.torch2.11.0":
    raise RuntimeError("Use the official ExLlamaV3 release pinned in the reference extra")
root = args.output
root.mkdir(parents=True, exist_ok=True)
print("ExLlamaV3", version("exllamav3"), "PyTorch", torch.__version__)
cfg = Config.from_directory(str(args.model))
tok = Tokenizer(cfg)
model = Model.from_config(cfg)
cache = Cache(
    model,
    max_num_tokens=8192,
    max_batch_size=1,
    recurrent_dtype=torch.half,
    layer_type=CacheLayer_quant,
    k_bits=4,
    v_bits=4,
)
model.load(max_chunk_size=2048, max_batch_size=1)
answers = [
    "A join combines rows from two relations using a matching condition. The query planner estimates the number of rows and chooses a physical algorithm. For instance, a hash join builds a hash table on the smaller input and probes it with rows from the larger input.",
    'from collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int):\n        if capacity < 1:\n            raise ValueError("capacity must be positive")\n        self.capacity = capacity\n        self.data = OrderedDict()\n',
    "潮汐是海水在月球和太阳引力作用下发生的周期性涨落。月球对地球各处的引力大小和方向略有不同，这种差异产生了引潮力。由于地球自转，许多沿海地区每天会经历两次高潮和两次低潮。",
    "Let X be a matrix with linearly independent columns. The objective is the sum of squared residuals, S(b) = (y - Xb)^T(y - Xb). Differentiating with respect to b gives the normal equations X^T X b = X^T y.",
]
cases = list(zip(TASKS, answers, strict=True))
cases.extend(
    [
        (
            "Rewrite this sentence for a child: Condensation occurs as water vapor cools.",
            "When the air gets colder, the water you cannot see in it turns into tiny drops. You can see this on a cold glass of water.",
        ),
        (
            "Fix this Python code and explain why: def append(x, items=[]): items.append(x); return items",
            "def append(x, items=None):\n    if items is None:\n        items = []\n    items.append(x)\n    return items\n\nPython evaluates default arguments once, when it defines the function.",
        ),
        (
            "Return one JSON call to weather(city, unit) for Tokyo in Celsius.",
            '{"name": "weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}',
        ),
        (
            "Return JSON calls to price(symbol) for both ABC and XYZ, as an array.",
            '[{"name": "price", "arguments": {"symbol": "ABC"}}, {"name": "price", "arguments": {"symbol": "XYZ"}}]',
        ),
        (
            "The only tool is a calculator. Can you check whether my train has left?",
            "I can’t check live train departures with a calculator. The station departure board or the rail operator’s app should show the latest status.",
        ),
    ]
)

for n in [80, 240]:
    context = "".join(f"Sensor {i} measured {i * 37 % 101} units.\n" for i in range(n))
    content = f"Case {n}-1-0-0\n{context}List all readings in reverse order as a JSON array of sensor and value pairs."
    answer = json.dumps([{"sensor": i, "value": i * 37 % 101} for i in reversed(range(n - 5, n))])
    cases.append((content, answer))
# The final prompt token predicts response[0]. Feed each reference token back
# into both engines, regardless of their sampled token.
trace = []
with torch.inference_mode(), (root / "exl.f16").open("wb") as out:
    for question, answer in cases:
        prompt = tok.encode_part(question, False)
        response = tok.encode_part(answer, False)
        if not prompt or not response or len(prompt) + len(response) > 4096:
            raise ValueError("Invalid example length")
        trace.append(dict(tokens=prompt + response, start=len(prompt), end=len(prompt) + len(response)))
        ids = torch.tensor([prompt + response], dtype=torch.long)
        state = cache.get_test_state(0)
        pos = 0
        while pos < ids.shape[-1] - 1:
            end = min(pos + 2048, len(prompt) - 1) if pos < len(prompt) - 1 else pos + 1
            n = model.caps.get("prev_ids", 0)
            prev = torch.full((1, n), -1, dtype=torch.long)
            if n and pos:
                prev[:, -min(n, pos) :] = ids[:, max(0, pos - n) : pos]
            params = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": pos,
                "batch_shape": (1, 4096),
                "recurrent_states": [state],
                "prev_ids": prev,
            }
            if end < len(prompt):
                model.prefill(ids[:, pos:end], params)
            else:
                logits = model.forward(ids[:, pos:end], params)
                if logits.numel() != 248320:
                    raise ValueError(f"Unexpected logits shape {logits.shape}")
                logits.half().cpu().numpy().tofile(out)
            pos = end
        print("scored", len(prompt), len(response), flush=True)
        state.free()
(root / "trace.json").write_text(json.dumps(trace) + "\n")
