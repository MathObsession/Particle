# Curated MoE model library

The model library offers Sarvam 30B as Default, eleven other main models, and three Fast models. Search filters these entries and accepts only approved source and quantization variants. Graph availability cannot add models to the product catalog.

## Models

| Model | Preferred source |
| --- | --- |
| **Sarvam 30B · Default** | [MathObsession/sarvam-30b-particle](https://huggingface.co/MathObsession/sarvam-30b-particle) |
| Qwen3.6-35B-A3B | [mlx-community/Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) |
| Qwen3-Coder-30B-A3B | [mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit) |
| GLM-4.7-Flash | [mlx-community/GLM-4.7-Flash-4bit](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit) |
| NVIDIA Nemotron 3.5 Lightning 30B-A3B | [mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit](https://huggingface.co/mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit) |
| Qwen3-30B-A3B-Thinking-2507 | [mlx-community/Qwen3-30B-A3B-Thinking-2507-4bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Thinking-2507-4bit) |
| Qwen3-30B-A3B-Instruct-2507 | [mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit) |
| Gemma 4 26B-A4B | [mlx-community/gemma-4-26b-a4b-it-4bit](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) |
| Qwen3-30B-A3B | [mlx-community/Qwen3-30B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit) |
| GPT-OSS-20B | [mlx-community/gpt-oss-20b-MXFP4-Q8](https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8) |
| DeepSeek-Coder-V2-Lite-Instruct | [mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit](https://huggingface.co/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit) |
| Inkling 2 Mini (RCO 3.5 bpw) | [hermitdave/Inkling-2-Mini-MLX-RCO-3.5bpw](https://huggingface.co/hermitdave/Inkling-2-Mini-MLX-RCO-3.5bpw/tree/ed3f35e6a047ae43e16ee09657102db56938363e) |

## Fast

| Model | Preferred source |
| --- | --- |
| Qwen1.5-MoE-A2.7B-Chat | [mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit](https://huggingface.co/mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit) |
| DeepSeekMoE-16B-Chat | [BlueMoonlight/deepseek-moe-16b-chat-mlx-4Bit](https://huggingface.co/BlueMoonlight/deepseek-moe-16b-chat-mlx-4Bit) |
| MiniCPM-MoE-8x2B | [openbmb/MiniCPM-MoE-8x2B](https://huggingface.co/openbmb/MiniCPM-MoE-8x2B) |

Fast is a collection label, not a measured throughput guarantee. MiniCPM's original checkpoint is BF16 and substantially larger than a 4-bit export; native byte-preserving conversion does not silently requantize it. Memory and disk requirements still apply.

## Conversion and execution

The existing graph compiler remains an internal implementation mechanism. Catalog admission checks repository identity and configuration dimensions, followed by full header, graph, tokenizer/template and quantization inspection. Related dense, vision-specific, altered or unrelated checkpoints are excluded even when their names partially match. Local imports retain local provenance and must match a supported structural family; tensor metadata alone cannot establish training identity.

Added native Qwen2-MoE, DeepSeek-MoE and MiniCPM-MoE graphs preserve their respective shared branches, route normalization, attention biases and MiniCPM embedding/residual/output scaling. Nemotron's named block schedule is normalized into the bundled hybrid graph's schedule. Repository `auto_map` pointers are ignored only where a native implementation exists; downloaded repository code is never executed.

Unused vision, MTP and backend-redundant source tensors are retained in a checksummed `source-only.bin` archive. They remain part of the exact conversion inventory and original source hash, but are not loaded into inference memory. Gemma uses the text graph and retains its native attention schedule. Original quantization, source files and model licenses are preserved.

MiniCPM's original PyTorch ZIP64 state dictionary can be inspected and ingested by a bounded native data-only reader. It recognizes tensor metadata/storage references, checks bounds, endianness and contiguous strides, and copies original tensor bytes. It never invokes pickle functions, imports Python modules, or loads arbitrary objects. Unsupported archive encodings receive an error. Remote storage headers use a bounded queue; no whole checkpoint is loaded for inspection.

Each installed supported model has its own expert count, cache, read workers, prompt chunk and context profile. Switching to a shorter-context model also bounds its response allowance. Native expert selection is the reference; reducing experts remains explicitly experimental. New graph paths are early-access Chat; model names containing Coder do not by themselves qualify coding-tool execution.

Inkling 2 Mini uses a native text graph with 48 layer visits, bounded expert paging, and separate sliding-window or full-attention state and short-convolution history per visit. The converter keeps the mixed 3/4/6/8-bit affine matrices in their original format. The fused gate/up projection stays packed, prefill evaluates up to 16 rows per work unit, and only its last row is projected to vocabulary logits. The per-model profile sizes expert slots and context for the Mac, with a 32,768-token implementation ceiling. Native eight-expert routing is the reference. The indexed trunk occupies about 12.77 GB before pack alignment and metadata.

Inkling support in Particle covers text Chat, including Instant and Thinking. Indexed vision tensors are preserved in the pack’s source-only archive. The separately published DSpark/MTP sidecar, image input, quantized KV and Code tools are outside this adapter. Publisher memory and throughput figures use a different runtime and machine. [Pinned model card](https://huggingface.co/hermitdave/Inkling-2-Mini-MLX-RCO-3.5bpw/tree/ed3f35e6a047ae43e16ee09657102db56938363e)

Particle 0.6.3.1 uses one routed expert binding per Inkling layer visit for the gate/up and down projections. During decode and speculative verification, selected loop experts stay in RAM across repeat visits while cache slots are available. Expert buffers remain within the configured cache budget. Adjacent missing experts share a read of up to 8 MiB, with a SHA-256 check for each expert. Read concurrency adapts to recent expert reads per token, cache hit rate, and allocator headroom. Memory pressure reduces cache capacity and serializes new reads.

Compatible 3-bit Inkling experts use a dedicated Metal matrix-vector path for single-token decode. Both projections read from the same cached packed expert buffers, and the next router synchronizes when it needs its inputs. The cache reallocates some slots among physical layers using observed repeat misses, under the same total slot budget. Prefill and batched verification read typed views of the packed weights through MLX. [M2 validation](particleone/INKLING_METAL.md)

Metal kernels fuse the gated expert activation and advance the four-tap convolution history on single-token decode. Inkling's looped transformer carries separate state per layer visit. The decode kernel advances that state from the preceding three entries and the current token. Multi-token verification retains the existing rollback-capable convolution path.

### Inkling DFlash2 speculative decoding

Starting in Particle 0.6.3, loading the pinned Inkling model in Chat automatically checks for the DFlash2 companion. Particle uses the existing verified checkpoint or downloads approximately 990 MB to its managed Models folder in the background. Chat can start during the download. The worker checks again at the start of the next reply. Settings → Model details shows draft acceptance or the reason for serial decoding.

Particle downloads Inco AI’s original BF16 checkpoint and verifies its pinned SHA-256. It converts the draft’s main projections to 4-bit MLX affine in memory and shares Inkling’s normalized token embeddings and output head. The r0b0tlab derivative is a re-encoding of the same trained draft for EXL3 runtimes. [Inco AI checkpoint](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) · [r0b0tlab model card](https://huggingface.co/r0b0tlab/Inkling-2-Mini-DFlash2-EXL3-4.00bpw-SAGE-REXL3)

As in llama.cpp’s DFlash2 path, the draft proposes a block from the committed target features and selects a path through the candidate tokens. Inkling evaluates the anchor and proposals together. Particle uses the existing target sampler at every position and keeps the matching prefix. It rolls back both attention and short-convolution state at the first mismatch. The draft uses a bounded 2047-token target-feature window. The verifier tries one proposal at a time on 8 GB Macs and up to two on larger Macs. [llama.cpp implementation](https://github.com/ggml-org/llama.cpp/blob/db1165480c214ae0634bb6ad8a6ddc3783f6022b/docs/speculative.md#dflash2-draft-dflash2) · [MLX-VLM reference](https://github.com/Blaizzy/mlx-vlm/blob/e8035ae3b9740d5e3fc6cb0de4894132d60c8682/mlx_vlm/speculative/drafters/dflash2/dflash2.py)

Saved context, routing and expert-cache settings carry through to the worker. It first times serial decoding and falls back if memory headroom or measured verification latency make drafting unsuitable. The process-footprint check is a soft limit. CLI runs can opt in with `--inkling-draft /path/to/Inkling-2-Mini-DFlash2.safetensors`.

In one 25-output-token greedy pilot on an 8 GB M2 Air, serial decoding measured 0.77 tokens/s and 2.59 GB peak process footprint. Automatic drafting measured 0.85 tokens/s and 2.99 GB, matched the serial reply byte for byte, and accepted both proposals before the speed guard returned to serial. This short run does not establish a sustained speedup.

## Existing installations

The original Sarvam backend and pinned, verified v1 pack are restored as Default. Churo Chat and Churo Code retain their existing prompts, formatting, expert settings and worker. Existing Sarvam paths register in place without copying weights. Chronos, Mixtral and other models outside the collection remain unavailable for selection. Their files, registry entries and conversations are retained; Installed explains the change and still allows removal. First launch opens the curated library instead of automatically downloading Sarvam. No old model files or chats are deleted during the catalog change.

All curated entries are visible immediately. Install appears only after inspection passes. Cached compatible revisions avoid repeating tensor-header inspection during ordinary browsing.

## Evidence and limits

Metadata inspection is distinct from a complete model inference qualification. Focused synthetic byte/parity checks exercise the new graph and archive paths; no complete pretrained checkpoints are downloaded just to test this update. There is no universal speed, memory-fit, long-context quality or tool-call guarantee.

Implementation references: [MLX LM Qwen2-MoE](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen2_moe.py), [MLX LM DeepSeek](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek.py), [OpenBMB MiniCPM model](https://huggingface.co/openbmb/MiniCPM-MoE-8x2B/blob/main/modeling_minicpm.py), [PyTorch serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html). These references inform bundled native code; model repositories are not executed.
