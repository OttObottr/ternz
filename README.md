# ternz

Lossless streaming archiver (`TERNZ4`) for ternary neural network checkpoints in GGUF format (`{-1, 0, +1}` weights in `I2_S`, `Q2_0`, `PQ2_0`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, plus F16/BF16/F32/Q4_K/Q6_K side tensors). Single Rust file, no dependencies. Unpacking restores the original GGUF byte-for-byte.

## Files

| File | What it is |
|---|---|
| `ternz.rs` | Encoder + decoder (single file) |
| `bonsai_1_7b_g64.tz` | PrismML Ternary-Bonsai-1.7B (`Q2_0` g64), compressed with `ternz pack --sign` |
| `LICENSE` | Apache License 2.0 |
| `NOTICE` | Attribution for ternz, PrismML Bonsai, and Qwen3 |

## Build

```sh
rustc -D warnings -O ternz.rs -o ternz
```

## Use the included model

```sh
# 1. Restore the original GGUF (byte-identical to PrismML's upload)
./ternz unpack bonsai_1_7b_g64.tz Ternary-Bonsai-1.7B-Q2_0_g64.gguf

# 2. Optional: confirm it matches upstream
shasum -a 256 Ternary-Bonsai-1.7B-Q2_0_g64.gguf
# 6d0ecb3d9055969b5cde332b6fdb60e67ed3599e9f73e56b977731e1467e5c91

# 3. Run it with upstream llama.cpp (e.g. `brew install llama.cpp`)
llama-cli -m Ternary-Bonsai-1.7B-Q2_0_g64.gguf -p "The capital of France is" -n 64
```

## Compress your own

```sh
./ternz pack   model.gguf model.tz          # default, single pass (k=0)
./ternz pack --sign model.gguf model.tz     # optional gated low-rank sign stage
./ternz unpack model.tz restored.gguf
cmp model.gguf restored.gguf                # prints nothing = lossless
```

`-` means stdin/stdout, so `./ternz unpack - - < model.tz > restored.gguf` works. Unpacking runs in bounded memory.

## Result (Ternary-Bonsai-1.7B, Q2_0 g64)

| | bytes |
|---|---:|
| Original GGUF | 490,163,968 |
| `bonsai_1_7b_g64.tz` | 360,394,737 (-26.47%) |

- Upstream GGUF SHA-256: `6d0ecb3d9055969b5cde332b6fdb60e67ed3599e9f73e56b977731e1467e5c91`
- Archive SHA-256: `34dd1a08c34a9880b7ead3b5fc0cac59ba58eeb0c5f8993ec8896ee3b4689988`

## Attribution

The included checkpoint is PrismML's [Ternary-Bonsai-1.7B](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf) (Apache-2.0), built from Qwen3-1.7B (Copyright 2024 Alibaba Cloud, Apache-2.0). Created using Bonsai by Prism ML. The weights are unmodified; see `NOTICE`.

## License

Apache License 2.0 (`LICENSE`). Keep `LICENSE` and `NOTICE` with any redistribution.
