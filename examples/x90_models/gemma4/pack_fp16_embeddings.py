"""Pack the two Gemma 4 lookup tables for the CANN-LM FP16 device engine."""

import json
import struct
from pathlib import Path

import numpy as np


def write_fp16_table(source, destination, data_start, tensor, expected_shape):
    if tensor["dtype"] != "BF16" or tensor["shape"] != expected_shape:
        raise ValueError(f"Unexpected checkpoint tensor: {tensor}")
    begin, end = tensor["data_offsets"]
    size = 2 * expected_shape[0] * expected_shape[1]
    if end - begin != size:
        raise ValueError("Tensor length disagrees with its dimensions")
    source.seek(data_start + begin)
    remaining = size
    while remaining:
        chunk = source.read(min(8 * 1024**2, remaining))
        if not chunk or len(chunk) % 2:
            raise EOFError("Incomplete BF16 checkpoint tensor")
        bits = np.frombuffer(chunk, dtype="<u2").astype("<u4") << 16
        values = bits.view("<f4").astype("<f2")
        if not np.isfinite(values).all():
            raise ValueError("Embedding contains non-finite FP16 values")
        destination.write(values.tobytes())
        remaining -= len(chunk)


def main():
    root = Path(__file__).resolve().parent
    model = root / "output" / "hf"
    text = json.loads((model / "config.json").read_text(encoding="utf-8"))["text_config"]
    vocab = text["vocab_size"]
    hidden = text["hidden_size"]
    layer_width = text["num_hidden_layers"] * text["hidden_size_per_layer_input"]
    output_dir = root / "output" / "runtime"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "gemma4.fp16.embedding_weights"
    partial = output.with_suffix(".part")
    with (model / "model.safetensors").open("rb") as source, partial.open("wb") as destination:
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
        for name, width in (("embed_tokens", hidden), ("embed_tokens_per_layer", layer_width)):
            tensor = header[f"model.language_model.{name}.weight"]
            write_fp16_table(source, destination, 8 + header_size, tensor, [vocab, width])
        # Both tables contain raw floating point weights. The graph applies the
        # Gemma hidden-size multipliers, leaving unit scales for the engine.
        row_scales = np.ones(vocab, dtype="<f2").tobytes()
        destination.write(row_scales)
        destination.write(row_scales)
    if partial.stat().st_size != 2 * vocab * (hidden + layer_width + 2):
        raise ValueError("Packed embedding size disagrees with the engine layout")
    partial.replace(output)
    print(f"{output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
