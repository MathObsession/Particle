# Third-party software and model terms

TurboFieldfare repository source is licensed under the
[Apache License 2.0](LICENSE). That license applies to TurboFieldfare's own source
and documentation. It does not relicense model weights or third-party
packages.

This file records the dependency review performed on 2026-07-15. It is an
attribution aid, not legal advice. Anyone distributing a compiled product must
also preserve the license and NOTICE material required by the exact dependency
versions included in that product.

## Model weights

Model weights are not included in this repository. The installer downloads
the pinned revision
`0d77464eeb233a2da68ebf9d7dc4edaac7db956d` of
[`mlx-community/gemma-4-26b-a4b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit)
and repacks it locally. Its model card describes it as an Apache-2.0
quantization of Google's Gemma 4 26B-A4B instruction checkpoint.
Google publishes Gemma 4 under the
[Apache License 2.0](https://ai.google.dev/gemma/apache_2).

Downloaded weights remain a separate work governed by their source terms. Do
not redistribute weights as part of TurboFieldfare releases.

## Swift package graph

The following table covers the complete graph reported by
`swift package show-dependencies` from the checked-in
[`Package.resolved`](Package.resolved). Exact revisions are recorded there.

| Package | Version | License in locked checkout |
| --- | --- | --- |
| [swift-transformers](https://github.com/huggingface/swift-transformers) | 1.3.3 | Apache-2.0 |
| [swift-jinja](https://github.com/huggingface/swift-jinja) | 2.3.6 | Apache-2.0 |
| [swift-huggingface](https://github.com/huggingface/swift-huggingface) | 0.9.0 | Apache-2.0 |
| [EventSource](https://github.com/mattt/EventSource) | 1.4.1 | MIT |
| [swift-nio](https://github.com/apple/swift-nio) | 2.101.3 | Apache-2.0; upstream NOTICE applies |
| [swift-atomics](https://github.com/apple/swift-atomics) | 1.3.0 | Apache-2.0 with Runtime Library Exception |
| [swift-collections](https://github.com/apple/swift-collections) | 1.5.1 | Apache-2.0 with Runtime Library Exception |
| [swift-system](https://github.com/apple/swift-system) | 1.6.4 | Apache-2.0 with Runtime Library Exception |
| [swift-crypto](https://github.com/apple/swift-crypto) | 4.5.0 | Apache-2.0; upstream NOTICE applies |
| [swift-asn1](https://github.com/apple/swift-asn1) | 1.7.0 | Apache-2.0; upstream NOTICE applies |
| [yyjson](https://github.com/ibireme/yyjson) | 0.12.0 | MIT |
| [SwiftMath](https://github.com/mgriebling/SwiftMath) | revision `1d2c908` | MIT; bundled math fonts are GUST and OFL |

No copyleft or custom non-commercial license was found in this resolved graph.
The dependency license files remain authoritative. For binary distribution,
collect their license and NOTICE files from the exact revisions in
`Package.resolved`; do not treat this summary as a substitute for that bundle.

## Particle model library additions (November 2026)

The native experimental Chronos worker uses MLX Swift 0.32.3 and MLX Swift LM
3.32.3 (MIT, copyright Apple Inc.), plus Swift Numerics 1.1.1 (Apache-2.0 with
Runtime Library Exception) and Swift Syntax 603.0.2 (Apache-2.0 with Runtime
Library Exception). Exact revisions remain in `Package.resolved`. MLX license
texts are preserved under `Scripts/particleone/` and bundled with the app.
The streamed expert adapter follows the upstream Qwen3.5 MoE graph and selected
expert operations; source comments identify the adapted router expression.

Chronos conversion preserves the original checkpoint bytes, model card, license
files and pinned provenance. The first source is
`Lifeboat78/Chronos-Ornith-1.5-35B-A3B-MLX-3bit` at
`a982bb2ed776bf0db64375de480a1d0a00475a99`; its model-card license is MIT.
Model weights are downloaded separately, never included in the application.

The native Inkling 2 Mini text adapter follows the Apache-2.0 Inkling 2
equations in Hugging Face's MLX-VLM implementation, copyright 2026 The
HuggingFace Team. The pinned checkpoint is hermitdave's RCO quantization of
Thinking Machines Lab's Inkling 2 Mini and has an Apache-2.0 model card.
[Reference implementation](https://github.com/Blaizzy/mlx-vlm/blob/e8035ae3b9740d5e3fc6cb0de4894132d60c8682/mlx_vlm/models/inkling2/language.py) · [Model card](https://huggingface.co/hermitdave/Inkling-2-Mini-MLX-RCO-3.5bpw/tree/ed3f35e6a047ae43e16ee09657102db56938363e)

The packed Inkling Metal projection follows the 3-bit affine dot product and
reduction order in Apple's MIT-licensed MLX kernels. [Pinned MLX kernel](https://github.com/ml-explore/mlx/blob/1f8e74e3f12f31365464a6867c6579f0e9b29d85/mlx/backend/metal/kernels/quantized.h)

The experimental Inkling draft uses Inco AI's Apache-2.0 DFlash2 checkpoint.
The Swift implementation follows Inco AI's draft specification and the
MLX-VLM DFlash2 reference. The worker quantizes its main projections in memory.
[Pinned draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) · [MLX-VLM reference](https://github.com/Blaizzy/mlx-vlm/blob/e8035ae3b9740d5e3fc6cb0de4894132d60c8682/mlx_vlm/speculative/drafters/dflash2/dflash2.py)

## Particle GGML K-quant compatibility

The Q4_K, Q5_K, and Q6_K block decoding in Particle’s Metal kernels and independent CPU validation follows ggml-org/llama.cpp’s MIT-licensed `ggml/src/ggml-quants.c` and `ggml/src/ggml-common.h`. Copyright (c) 2023–2026 The ggml authors. The MIT permission notice is preserved in `docs/licenses/GGML-MIT.txt`. Particle does not embed or invoke the llama.cpp inference engine.

Sarvam tokenizer sidecars are obtained from sarvamai/sarvam-30b revision 071ae95e933605ca1104a6b4524a36a98488efa4; the fetch helper pins SHA-256 digests and downloads no model weights. The Sarvam model and tokenizer remain subject to their upstream terms.
