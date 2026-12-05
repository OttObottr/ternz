# ternz

Lossless streaming archiver (`TERNZ4`) for ternary neural network checkpoints in GGUF format (`{-1, 0, +1}` weights in `I2_S`, `Q2_0`, `PQ2_0`, `TQ1_0`, `TQ2_0`, `PTQ1_0`, plus F16/BF16/F32/Q4_K/Q6_K side tensors). Single Rust file, no dependencies. Unpacking restores the original GGUF byte-for-byte.

**Compressed model:** [OttObottr/Bonsai-1.7B-ternz](https://huggingface.co/OttObottr/Bonsai-1.7B-ternz) on Hugging Face

## Build

```sh
rustc -D warnings -O ternz.rs -o ternz
```

## Use

```sh
./ternz pack   model.gguf model.tz          # default, single pass (k=0)
./ternz pack --sign model.gguf model.tz     # optional gated low-rank sign stage
./ternz unpack model.tz restored.gguf
cmp model.gguf restored.gguf                # prints nothing = lossless
```

`-` means stdin/stdout, so `./ternz unpack - - < model.tz > restored.gguf` works. Unpacking runs in bounded memory.

## Try it on a compressed model

```sh
# Download the archive from Hugging Face
hf download OttObottr/Bonsai-1.7B-ternz bonsai_1_7b_g64.tz --local-dir .

# Restore the original GGUF (byte-identical to PrismML's upload)
./ternz unpack bonsai_1_7b_g64.tz Ternary-Bonsai-1.7B-Q2_0_g64.gguf
shasum -a 256 Ternary-Bonsai-1.7B-Q2_0_g64.gguf
# 6d0ecb3d9055969b5cde332b6fdb60e67ed3599e9f73e56b977731e1467e5c91

# Run it with upstream llama.cpp
llama-cli -m Ternary-Bonsai-1.7B-Q2_0_g64.gguf -p "The capital of France is" -n 64
```

## Results

| Model | Original GGUF (bytes) | ternz `--sign` (bytes) | Reduction |
|---|---:|---:|---:|
| PrismML Ternary-Bonsai-1.7B (`Q2_0` g64) | 490,163,968 | 360,394,737 | -26.47% |
| Microsoft BitNet b1.58 2B-4T (`I2_S`) | 1,187,801,280 | 940,444,391 | -20.82% |

Both restore byte-for-byte with `cmp`. Models are the unmodified upstream Hugging Face releases (SHA-256 verified).

## License

Apache License 2.0 (`LICENSE`). See `NOTICE`.
