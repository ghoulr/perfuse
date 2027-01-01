"""Pack the official X-ASR 160 or 1920 ms FP32 checkpoint for Perfuse (offline only)."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx.numpy_helper import to_array


# The exporter assigns anonymous names and a fixed order to folded tensors.
# Check the exact release before relying on the layout.
ENCODERS = {
    160: "821a1dfb9027915ca014080abfa658346be0e2d0bf8b2027f0b6dd29fffe0c4b",
    1920: "4b631cb46ae8d9210e84887d71970bc149eddd49b7bc59a32dba57bc229c9bc5",
}
SHARED = {
    "decoder-{ms}ms.onnx": "3658368d274a5d5fd39a7ac20c46bed0ad9cfea1f0feddef30d5d89797c1f499",
    "joiner-{ms}ms.onnx": "03781c98165a2385024c9cecdd2b6b13310d81db23a62c7da420782c2915cf81",
    "tokens.txt": "b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c",
}
FORMATS = {
    (1920, "fp32"): ("zipformer.fp32", b"XASR1921"),
    (160, "fp8"): ("zipformer-160.fp8", b"XASR160Q"),
    (160, "fp16"): ("zipformer-160.fp16", b"XASR160H"),
    (160, "fp32"): ("zipformer-160.fp32", b"XASR1601"),
}


def pack_layer(bias, matrices, position, chunk, left):
    # Attention projection and shared relative-position table.
    yield matrices[0].T
    yield bias[2]
    yield position[1000 - chunk - left : 999 + chunk] @ matrices[1]
    for weight, offset in [(2, 7), (4, 13), (6, 3), (12, 9), (14, 5), (20, 11)]:
        yield matrices[weight].T
        yield bias[offset]
        yield matrices[weight + 1].T
        yield bias[offset + 1]
    for weight, offset in [(8, 15), (16, 21)]:
        yield matrices[weight].T
        yield from bias[offset : offset + 5]
        # Fold the left/right edge corrections into the chunkwise convolution scale.
        lo, hi = matrices[weight + 1 : weight + 3]
        width = min(chunk, lo.shape[1])
        scale = np.ones((chunk, len(lo)), dtype=np.float32)
        scale[:width] += lo[:, :width].T
        scale[-width:] += hi[:, -width:].T
        yield scale
        yield matrices[weight + 3].T
        yield bias[offset + 5]
    yield from (bias[0], bias[1], bias[28], np.exp(bias[27]))


def encoder_weights(src, ms):
    graph = onnx.load(src / f"encoder-{ms}ms.onnx").graph
    w = [to_array(v) for v in graph.initializer]
    position = to_array(graph.node[178].attribute[0].t)
    for i in (556, 558, 560):
        yield w[i].transpose(0, 2, 3, 1)
        yield w[i + 1]
    yield from w[562:568]
    yield from (w[572].T, w[568], w[570], np.exp(w[569]))
    left = 96 if ms == 160 else 256
    b, m = 0, 573
    for layers, stride in zip((2, 2, 4, 5, 4, 2), (1, 2, 4, 8, 4, 2)):
        if stride > 1:
            yield w[m]
            m += 1
        for _ in range(layers):
            yield from pack_layer(w[b:b + 29], w[m:m + 22], position, ms // 20 // stride, left // stride)
            b += 29
            m += 22
        if stride > 1:
            yield w[b]
            b += 1
    yield from (w[996], w[997].T, w[571])


def decoder_weights(src, ms):
    for name in ("decoder", "joiner"):
        for tensor in onnx.load(src / f"{name}-{ms}ms.onnx").graph.initializer:
            yield to_array(tensor)


def fp8_projection(weight):
    # Nearest-even E4M3FN with one scale per output channel.
    m, k = weight.shape
    peak = np.max(np.abs(weight), axis=1)
    scales = np.where(peak > 0, peak / 448, np.float32(1))
    v = weight / scales[:, None]
    mag = np.abs(v)
    exponent = np.where(mag == 0, -6, np.maximum(np.frexp(mag)[1] - 1, -6))
    code = ((exponent + 6) * 8 + np.rint(np.ldexp(mag, 3 - exponent))).astype("u1")
    code |= np.signbit(v).astype("u1") << 7
    if k <= 256 and k % 32 == 0 and m % 16 == 0:
        # Two m16n8k16 Tensor Core tiles per uint4. Each lane receives eight packed pairs.
        code = code.reshape(m // 16, 2, 8, k // 32, 2, 2, 4, 2).transpose(0, 3, 2, 6, 4, 5, 1, 7)
    return code, scales


def packed_tensors(src, ms, fp16, fp8):
    dtype = "<f2" if fp16 else "<f4"
    for tensor in encoder_weights(src, ms):
        if fp8 and tensor.ndim == 2 and tensor.size >= 65536:
            yield from fp8_projection(tensor)
        else:
            yield tensor.astype(dtype, copy=False)
    for tensor in decoder_weights(src, ms):
        half = fp16 or (fp8 and tensor.ndim == 2)
        yield tensor.astype("<f2" if half else "<f4", copy=False)


def main(src, dest, ms, fp16, fp8):
    precision = "fp8" if fp8 else "fp16" if fp16 else "fp32"
    filename, magic = FORMATS[ms, precision]
    for other, _ in FORMATS.values():
        if other != filename and (dest / other).exists():
            raise ValueError(f"Conflicting X-ASR weights: {dest / other}. Use a separate output directory.")
    files = {"encoder-{ms}ms.onnx": ENCODERS[ms], **SHARED}
    for pattern, digest in files.items():
        name = pattern.format(ms=ms)
        with (src / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unsupported X-ASR checkpoint: {name}")
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / filename).open("wb") as out:
        out.write(magic)
        for tensor in packed_tensors(src, ms, fp16, fp8):
            np.ascontiguousarray(tensor).tofile(out)
            align = 64 if fp8 else 16 * tensor.itemsize
            out.write(bytes(-tensor.nbytes % align))
    (dest / "tokens.txt").write_bytes((src / "tokens.txt").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--chunk-ms", choices=(160, 1920), type=int, default=1920)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp8", action="store_true", help="Store mixed FP8 weights for CUDA streaming")
    precision.add_argument("--fp16", action="store_true", help="Store CPU weights in FP16 with FP32 accumulation")
    args = parser.parse_args()
    if (args.fp16 or args.fp8) and args.chunk_ms != 160:
        parser.error("--fp16 and --fp8 require --chunk-ms 160")
    main(args.src, args.dest, args.chunk_ms, args.fp16, args.fp8)
