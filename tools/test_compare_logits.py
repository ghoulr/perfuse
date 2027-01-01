"""Small, GPU-independent corruption and numerical checks for compare_logits."""

import io
import json
import math
import struct
import unittest

from compare_logits import compare


def dump(second=(1, 0), dtype="fp16", tokens=(0, 1, 0)):
    header = dict(tokens=tokens, vocab_size=2, dtype=dtype)
    data = json.dumps(header).encode() + b"\n"
    for i, logits in enumerate([(0, 1), second], 1):
        data += struct.pack("<II", i, logits.index(max(logits)))
        if dtype == "bf16":
            data += b"".join(struct.pack("<f", x)[2:] for x in logits)
        else:
            data += struct.pack("<2e" if dtype == "fp16" else "<2f", *logits)
    return data


class Comparison(unittest.TestCase):
    def test_mixed_precision_and_shift(self):
        result = compare(io.BytesIO(dump(dtype="bf16")), io.BytesIO(dump((1001, 1000))))
        self.assertEqual(result["max_kl"], 0)
        self.assertEqual(result["top1_agreement"], 1)
        self.assertAlmostEqual(result["rows"][0]["ref_logp"], -math.log1p(math.exp(-1)))

    def test_changed_distribution_and_underflow(self):
        result = compare(io.BytesIO(dump((0, 0))), io.BytesIO(dump((-1000, 0), "fp32")))
        self.assertEqual(result["top1_agreement"], 0.5)
        self.assertAlmostEqual(result["rows"][1]["kl"], 500 - math.log(2))
        self.assertAlmostEqual(result["mean_kl"], 250 - math.log(2) / 2)

    def test_reject_corruption(self):
        valid = dump()
        for bad in (valid[:-1], valid + b"x", dump(tokens=(1, 1, 0)), dump((1, math.inf)),
                    valid[:-12] + valid[-24:-12], valid[:-8] + struct.pack("<I", 1) + valid[-4:]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(io.BytesIO(valid), io.BytesIO(bad))


if __name__ == "__main__":
    unittest.main()
