# Inkling packed Metal decode on M2

Particle 0.6.3.2 reads the original packed 3-bit expert matrices directly in a dedicated single-token Metal kernel. Gate/up and down use the same expert buffers. Each physical layer caches its experts across loop passes, while each of the 48 visits keeps its own attention and short-convolution state. The cache can transfer slots among equal-sized physical banks based on recent repeat misses. Swift and MLX still schedule the surrounding graph.

## Paired decode runs

The same release worker ran four alternating trials on a MacBook Air `Mac14,2` with 8 GiB of RAM and an internal Apple AP0256Z SSD. The Mac ran macOS 27.3 (`26C5047e`) and Apple Swift 6.4.2. Each trial received the same greedy prompt, generated 96 output tokens with 95 timed decode steps, and exited successfully. The model was the existing verified hermitdave Inkling 2 Mini pack at revision `ed3f35e6a047ae43e16ee09657102db56938363e`. Each process began with a fresh expert cache. The OS file cache was left intact. Disk bytes count reads requested by the worker, including cached filesystem reads. GPU utilization is the device-wide mean of the sampled macOS IOAccelerator counter during decode and includes graphics activity.

| Trial | Decode tokens/s | GPU utilization | Expert MiB/decode token | Peak process GiB |
| --- | ---: | ---: | ---: | ---: |
| MLX control 1 | 2.79 | 48.1% | 193.2 | 3.15 |
| Packed Metal 1 | 3.20 | 48.4% | 190.5 | 3.12 |
| MLX control 2 | 2.91 | 47.9% | 193.2 | 3.14 |
| Packed Metal 2 | 3.25 | 47.6% | 190.7 | 3.12 |

Across the timed decode steps, throughput rose from 2.84 to 3.22 tokens/s (+13.4%). All four trials emitted byte-identical greedy text. The packed kernel ran at all 4,560 timed layer visits in each candidate. The 5 tokens/s serial milestone, 7–9 tokens/s target, and 70–100% GPU utilization target remain open. Three-expert routing is an approximation and this experiment does not establish its quality relative to native eight-expert routing. The measured process footprint exceeds 2.8 GiB.

```sh
export PARTICLE_XCODE_DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
Scripts/particle test -c release --filter InklingTests

PARTICLE_INKLING_METAL_EXPERTS=1 "$WORKER" --model "$PACK" \
  --prompt 'Explain how an electric kettle knows when to turn itself off. Give a detailed step-by-step explanation in ordinary language.' \
  --temperature 0 --max-new 96 --max-context 16384 --active-experts 3 \
  --expert-cache-slots 16 --read-workers 4 --prefill-chunk 128 --desktop-events
```

`WORKER` points to the release `ParticleMLXCLI` executable and `PACK` to the verified Inkling `.particle` directory. Set `PARTICLE_INKLING_METAL_EXPERTS=0` for the MLX control. Both modes run serially without the optional draft. Five Inkling tests passed, including bit-identical Metal and MLX projection outputs at input widths 1,152 and 2,304. The local Xcode installation supplied the toolchain while the SD card held build outputs and caches.

The real model matched all initial and final vocabulary logits and greedy token IDs in alternating reference and candidate passes. Both checks exited zero with a maximum logit difference of zero. Use the same prompt, context, cache and read settings with `--validate-reference --validation-steps 16 --active-experts 3` or `--validate-reference --validation-steps 4 --active-experts 8`.

Build `20261130044556` passed the isolated desktop model-library smoke check. Its signed bundled worker generated eight tokens with the default kernel selection and logged all 336 timed visits. The installed copy launched from `~/Applications/Particle.app` with the same version and build.

## Smaller weight layout

The 8,975,863,424-byte ISTA-DASLab IQ2_S GGUF uses multiple quantization types across layers. Its routed expert weights average 2,355,264 bytes per expert, down 32.5% from the current 3,489,792-byte packed allocation. A bounded probe of 24 expert allocations across six physical layers read 57.6 MiB from the compact layout and 79.9 MiB from the current pack. Median read-and-hash times were 10.9 ms and 18.9 ms respectively. The files had different filesystem cache histories. At the same miss mix, the smaller allocations project about 129 MiB per decode token. The publisher reports 94.3% of the base model’s mean score on AIME25, GPQA-Diamond and LiveCodeBench v6. [Pinned GGUF and results](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/tree/f0da1097633dd7c2f5733e4077cff861be122245)

The complete GGUF passed its published SHA-256 and ran with the same user prompt on llama.cpp `b12855` (`9a278b02b`) using native eight-expert routing. The first run used `--n-gpu-layers 99 --cpu-moe -c 4096` and stopped before generation when macOS reported 10% free memory. A CPU-only retry exited zero after 32 output tokens at 1.91 tokens/s with a 3.45 GiB maximum resident set. Its output remained in the model’s thinking segment. The result establishes that the full file runs on the Mac, and leaves the quality of three-expert routing and throughput in Particle’s streaming engine unevaluated. [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases/tag/b12855)

```sh
llama-cli -m "$COMPACT_GGUF" --prompt "$PROMPT" --temp 0 -n 32 -c 1024 \
  -b 32 -ub 32 --load-mode mmap --no-warmup --fit off --n-gpu-layers 0 \
  --single-turn --simple-io --reasoning-effort none --perf --no-display-prompt \
  --offline --device none --verbosity 3
```

DSpark and DFlash2 comparisons follow the 5 tokens/s serial milestone. The published DFlash2 figures use seven proposals on an NVIDIA H200. TurboFieldfare's M2 figures use a different model, with Gemma-specific expert kernels and a 527–665-token measured output range. [DFlash2 evaluation](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2#evaluation) · [TurboFieldfare benchmarks](https://github.com/drumih/turbo-fieldfare/blob/f24e598528b19331eca79d79e7c5150832362bb7/docs/BENCHMARKS.md)
