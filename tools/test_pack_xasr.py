"""Exercise output selection without shipping an ONNX checkpoint."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pack_xasr


class PackXasr(unittest.TestCase):
    def test_repack_same_format_but_leave_conflicting_directories_untouched(self):
        formats = [
            (160, True, False, "zipformer-160.fp16", b"XASR160H"),
            (160, False, True, "zipformer-160.fp8", b"XASR160Q"),
            (160, False, False, "zipformer-160.fp32", b"XASR1601"),
            (1920, False, False, "zipformer.fp32", b"XASR1921"),
        ]
        digest = hashlib.sha256(b"").hexdigest()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(pack_xasr, "ENCODERS", {160: digest, 1920: digest}), \
                patch.object(pack_xasr, "SHARED", {}), patch.object(pack_xasr, "packed_tensors", return_value=()):
            src = Path(tmp)
            (src / "tokens.txt").write_bytes(b"tokens")
            for ms, half, fp8, filename, magic in formats:
                (src / f"encoder-{ms}ms.onnx").touch()
                dest = src / filename
                dest.mkdir()
                (dest / filename).write_bytes(b"old")
                pack_xasr.main(src, dest, ms, half, fp8)
                self.assertEqual((dest / filename).read_bytes(), magic)
                (dest / "tokens.txt").write_bytes(b"keep")
                for other_ms, other_half, other_fp8, other, _ in formats:
                    if filename == other:
                        continue
                    with self.subTest(old=filename, new=other), self.assertRaisesRegex(ValueError, "Conflicting"):
                        pack_xasr.main(src, dest, other_ms, other_half, other_fp8)
                self.assertEqual({p.name: p.read_bytes() for p in dest.iterdir()},
                                 {filename: magic, "tokens.txt": b"keep"})
