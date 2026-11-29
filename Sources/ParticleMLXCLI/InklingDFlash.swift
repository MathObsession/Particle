// DFlash2 inference equations follow Inco AI's Apache-2.0 checkpoint and the
// MLX-VLM implementation at e8035ae3b9740d5e3fc6cb0de4894132d60c8682.
import Foundation
import MLX
import MLXNN
import ParticleModelLibrary

/// A single, pinned DFlash2 variant. Quantize its large projections in memory
/// one at a time to native MLX affine weights. The source stays byte-identical.
final class InklingDFlash {
    static let features = [5, 23, 41, 48]
    static let window = 2047

    private struct Projection {
        let weight, scales, biases: MLXArray
        init(_ source: MLXArray) {
            let packed = quantized(source, groupSize: 64, bits: 4)
            (weight, scales, biases) = (packed.wq, packed.scales, packed.biases!)
            eval(weight, scales, biases)
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            quantizedMM(x, weight, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4)
        }
    }

    private struct Convolution {
        let base, projection: MLXArray
        func kernels(_ x: MLXArray) -> MLXArray {
            matmul(x, projection.T).reshaped(1, x.dim(1), 2, 2, 144)
        }
        func apply(_ x: MLXArray, _ kernels: MLXArray, stage: Int) -> MLXArray {
            let count = x.dim(1), rows = x.reshaped(1, count, 144, 16)
            let previous = concatenated([MLXArray.zeros([1, 1, 144, 16], dtype: x.dtype), rows[0..., ..<(count-1), 0..., 0...]], axis: 1)
            let now = base[stage, 0].reshaped(1, 1, 144, 16) + kernels[0..., 0..., stage, 0, 0...].expandedDimensions(axis: -1)
            let lag = base[stage, 1].reshaped(1, 1, 144, 16) + kernels[0..., 0..., stage, 1, 0...].expandedDimensions(axis: -1)
            return (rows * now + previous * lag).reshaped(x.shape)
        }
    }

    private final class Layer {
        let query, key, value, output, gate, up, down: Projection
        let qNorm, kNorm, inputNorm, postNorm: MLXArray
        let attention, feedForward: Convolution
        var keys: MLXArray?, values: MLXArray?
        init(read: (String, [Int]) throws -> MLXArray) throws {
            query = try Projection(read("self_attn.q_proj.weight", [4096, 2304]))
            key = try Projection(read("self_attn.k_proj.weight", [1024, 2304]))
            value = try Projection(read("self_attn.v_proj.weight", [1024, 2304]))
            output = try Projection(read("self_attn.o_proj.weight", [2304, 4096]))
            gate = try Projection(read("mlp.gate_proj.weight", [6912, 2304]))
            up = try Projection(read("mlp.up_proj.weight", [6912, 2304]))
            down = try Projection(read("mlp.down_proj.weight", [2304, 6912]))
            qNorm = try read("self_attn.q_norm.weight", [128])
            kNorm = try read("self_attn.k_norm.weight", [128])
            inputNorm = try read("input_layernorm.weight", [2304])
            postNorm = try read("post_attention_layernorm.weight", [2304])
            attention = try Convolution(base: read("attention_conv.base_kernel", [2, 2, 2304]),
                                        projection: read("attention_conv.kernel_projection.weight", [576, 2304]))
            feedForward = try Convolution(base: read("mlp_conv.base_kernel", [2, 2, 2304]),
                                          projection: read("mlp_conv.kernel_projection.weight", [576, 2304]))
        }
        func attend(to context: MLXArray, at position: Int, rope: RoPE) {
            let count = context.dim(1)
            let k = MLXFast.rmsNorm(key(context).reshaped(1, count, 8, 128), weight: kNorm, eps: 1e-6)
            let newKeys = rope(k.transposed(0, 2, 1, 3), offset: position)
            let newValues = value(context).reshaped(1, count, 8, 128).transposed(0, 2, 1, 3)
            func append(_ old: MLXArray?, _ new: MLXArray) -> MLXArray {
                let combined = old.map { concatenated([$0, new], axis: 2) } ?? new
                let first = max(0, combined.dim(2) - InklingDFlash.window)
                return contiguous(combined[0..., 0..., first..., 0...])
            }
            keys = append(keys, newKeys)
            values = append(values, newValues)
            eval(keys!, values!)
        }
        func callAsFunction(_ x: MLXArray, at position: Int, rope: RoPE) -> MLXArray {
            let count = x.dim(1)
            let normalized = MLXFast.rmsNorm(x, weight: inputNorm, eps: 1e-6)
            let a = attention.kernels(normalized)
            let z = attention.apply(normalized, a, stage: 0)
            let q = MLXFast.rmsNorm(query(z).reshaped(1, count, 32, 128), weight: qNorm, eps: 1e-6)
            let k = MLXFast.rmsNorm(key(z).reshaped(1, count, 8, 128), weight: kNorm, eps: 1e-6)
            let propKeys = rope(k.transposed(0, 2, 1, 3), offset: position)
            let propValues = value(z).reshaped(1, count, 8, 128).transposed(0, 2, 1, 3)
            let allKeys = keys.map { concatenated([$0, propKeys], axis: 2) } ?? propKeys
            let allValues = values.map { concatenated([$0, propValues], axis: 2) } ?? propValues
            let mixed = MLXFast.scaledDotProductAttention(
                queries: rope(q.transposed(0, 2, 1, 3), offset: position),
                keys: allKeys, values: allValues, scale: 1 / sqrt(128.0), mask: .none)
            let h = x + attention.apply(output(mixed.transposed(0, 2, 1, 3).reshaped(1, count, 4096)), a, stage: 1)
            let hNorm = MLXFast.rmsNorm(h, weight: postNorm, eps: 1e-6)
            let m = feedForward.kernels(hNorm)
            let input = feedForward.apply(hNorm, m, stage: 0)
            return h + feedForward.apply(down(silu(gate(input)) * up(input)), m, stage: 1)
        }
    }

    private let fc: Projection
    private let layers: [Layer]
    private let norm, hiddenNorm, predecessor, successor, selector: MLXArray
    private let rope = RoPE(dimensions: 128, traditional: false, base: 10_000)

    init(source: URL, cancelled: () -> Bool) throws {
        try InklingDraftCheckpoint.validateSize(source)
        let file = try FileHandle(forReadingFrom: source)
        defer { try? file.close() }
        try InklingDraftCheckpoint.verify(file, cancelled: cancelled)
        try file.seek(toOffset: 0)
        let first = try file.read(upToCount: 8) ?? Data()
        let count = first.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * $1.offset) }
        guard count > 0, count <= 64 * 1024 else { throw ModelLibraryError.invalid("Invalid DFlash2 tensor header.") }
        let header = try SafetensorsHeader(prefix: first + (file.read(upToCount: Int(count)) ?? Data()), fileBytes: Int64(InklingDraftCheckpoint.bytes))
        var used: Set<String> = []
        func read(_ name: String, _ shape: [Int]) throws -> MLXArray {
            if cancelled() { throw CancellationError() }
            guard let tensor = header.tensors[name], tensor.shape == shape, tensor.dtype == "BF16", used.insert(name).inserted else {
                throw ModelLibraryError.invalid("Incorrect DFlash2 tensor: \(name).")
            }
            try file.seek(toOffset: UInt64(tensor.offset))
            return try autoreleasepool {
                guard let data = try file.read(upToCount: Int(tensor.bytes)), data.count == tensor.bytes else {
                    throw ModelLibraryError.invalid("Truncated DFlash2 tensor.")
                }
                return MLXArray(data, shape, dtype: .bfloat16)
            }
        }
        fc = try Projection(read("fc.weight", [2304, 9216]))
        hiddenNorm = try read("hidden_norm.weight", [2304])
        norm = try read("norm.weight", [2304])
        layers = try (0..<5).map { index in
            try Layer { try read("layers.\(index)." + $0, $1) }
        }
        predecessor = try read("candidate_selector.predecessor_codebook", [201024, 256])
        successor = try read("candidate_selector.successor_codebook", [201024, 256])
        selector = try read("candidate_selector.hidden_projection.weight", [256, 2304])
        guard used.count == header.tensors.count else { throw ModelLibraryError.invalid("Unexpected DFlash2 tensors.") }
    }

    func reset() {
        for layer in layers { layer.keys = nil; layer.values = nil }
    }

    func append(features: MLXArray, at position: Int) {
        let ctx = MLXFast.rmsNorm(fc(features), weight: hiddenNorm, eps: 1e-6)
        for layer in layers { layer.attend(to: ctx, at: position, rope: rope) }
    }

    func propose(anchor: Int, count: Int, position: Int, model: InklingModel) -> [Int] {
        let block = MLXArray(([anchor] + Array(repeating: 200056, count: 7)).map(Int32.init)).reshaped(1, 8)
        var x = model.draftEmbedding(block)
        for layer in layers { x = layer(x, at: position, rope: rope) }
        let hidden = MLXFast.rmsNorm(x, weight: norm, eps: 1e-6)[0, 1..<(count+1), 0...]
        // The trained selector corrects raw scores before applying the
        // monotonic soft cap, which does not affect the greedy choice.
        let logits = model.draftLogits(hidden)
        let candidates = argPartition(logits, kth: -16, axis: -1)[0..., (-16)...]
        let unary = takeAlong(logits, candidates, axis: -1)
        let condition = matmul(hidden, selector.T)
        var previous = MLXArray(Int32(anchor))
        var result = [MLXArray]()
        for i in 0..<count {
            let choices = candidates[i]
            let edge = sum(predecessor[previous] * condition[i] * successor[choices], axis: -1)
            previous = choices[argMax(unary[i] + edge, axis: -1)]
            result.append(previous)
        }
        return stacked(result).asArray(Int32.self).map(Int.init)
    }
}
