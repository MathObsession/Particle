// Swift text adapter for the Inkling 2 looped graph. Attention, convolution
// and residual equations follow Hugging Face's Apache-2.0 MLX-VLM reference
// (Blaizzy/mlx-vlm, e8035ae3b9740d5e3fc6cb0de4894132d60c8682).
import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import ParticleModelLibrary

struct InklingConfiguration {
    let hidden, layers, vocabulary, outputVocabulary, experts, active, intermediate: Int
    let heads, kvHeads, headDim, localHeads, localKVHeads, localHeadDim: Int
    let relativeDim, relativeExtent, window, kernel, block, rank, passes, context: Int
    let core: Range<Int>
    let local: Set<Int>
    let normalizeResidual, normalizeValues: Bool
    let epsilon, qkClip, relativeClip, gateCap, upCap, logitCap, routeScale, logFloor, logAlpha: Float

    init(_ data: Data) throws {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let text = root["text_config"] as? [String: Any],
              let loop = text["loop_config"] as? [String: Any],
              let localLayers = text["local_layer_ids"] as? [Int] else {
            throw ModelLibraryError.invalid("Missing Inkling 2 text or loop configuration.")
        }
        func integer(_ key: String) -> Int { text[key] as? Int ?? 0 }
        func float(_ key: String) -> Float { (text[key] as? NSNumber)?.floatValue ?? 0 }
        hidden = integer("hidden_size")
        layers = integer("num_hidden_layers")
        vocabulary = integer("vocab_size")
        outputVocabulary = integer("unpadded_vocab_size")
        experts = integer("n_routed_experts")
        active = integer("num_experts_per_tok")
        intermediate = integer("intermediate_size")
        heads = integer("num_attention_heads")
        kvHeads = integer("num_key_value_heads")
        headDim = integer("head_dim")
        localHeads = integer("swa_num_attention_heads")
        localKVHeads = integer("swa_num_key_value_heads")
        localHeadDim = integer("swa_head_dim")
        relativeDim = integer("d_rel")
        relativeExtent = integer("rel_extent")
        window = integer("sliding_window_size")
        kernel = integer("sconv_kernel_size")
        block = integer("n_layers_per_attn_res_block")
        context = min(32768, integer("model_max_length"))
        let start = loop["core_start"] as? Int ?? -1
        let end = loop["core_end"] as? Int ?? -1
        rank = loop["gate_rank"] as? Int ?? 0
        passes = loop["num_passes"] as? Int ?? 0
        local = Set(localLayers)
        normalizeResidual = text["attn_res_normalize_values"] as? Bool ?? false
        normalizeValues = text["use_value_norm_no_gamma"] as? Bool ?? false
        epsilon = float("rms_norm_eps")
        qkClip = float("qk_l2_clip_threshold")
        relativeClip = float("rel_l2_clip_threshold")
        gateCap = float("mlp_gate_softcap")
        upCap = float("mlp_up_softcap")
        logitCap = float("final_logit_softcapping")
        routeScale = float("route_scale")
        logFloor = float("log_scaling_n_floor")
        logAlpha = float("log_scaling_alpha")
        guard root["model_type"] as? String == "inkling2_loop",
              text["model_type"] as? String == "inkling2_loop_text",
              loop["is_varloop"] as? Bool == false,
              text["q_bias"] as? Bool == false, text["o_bias"] as? Bool == false,
              integer("n_shared_experts") == 0, text["use_gate_bias"] as? Bool == true,
              (1...4096).contains(hidden), (2...64).contains(layers),
              (1...262144).contains(vocabulary), (1...vocabulary).contains(outputVocabulary),
              (2...256).contains(experts), (1...min(experts, 64)).contains(active),
              (1...8192).contains(intermediate),
              (1...64).contains(kvHeads), (1...64).contains(localKVHeads),
              (1...64).contains(heads), (1...64).contains(localHeads),
              heads.isMultiple(of: kvHeads), localHeads.isMultiple(of: localKVHeads),
              (1...128).contains(headDim), (1...128).contains(localHeadDim),
              (1...64).contains(relativeDim), (1...4096).contains(relativeExtent),
              (1...4096).contains(window), (2...8).contains(kernel), (1...layers).contains(block),
              (1..<layers).contains(start), (start+1...layers).contains(end),
              start.isMultiple(of: block), end.isMultiple(of: block),
              (1...256).contains(rank), (2...4).contains(passes), context >= 4096,
              local.count == localLayers.count, (localLayers.min() ?? 0) >= 0, (localLayers.max() ?? 0) < layers,
              [epsilon, qkClip, relativeClip, gateCap, upCap, logitCap, routeScale, logFloor]
                .allSatisfy({ $0.isFinite && $0 > 0 }), logAlpha.isFinite, logAlpha >= 0 else {
            throw ModelLibraryError.incompatible("Unsupported Inkling 2 loop, attention or routing configuration.")
        }
        core = start..<end
    }

    var visits: [Int] {
        Array(0..<core.lowerBound) + (0..<passes).flatMap { _ in core } + Array(core.upperBound..<layers)
    }

    // Charge the full-attention history and a second copy during prompt rewind.
    var kvBytesPerToken: Int64 {
        Int64(max(1, visits.filter { !local.contains($0) }.count) * kvHeads * headDim * 8)
    }
}

private final class InklingVisitCache: KVCache {
    let maxSize: Int?
    var useDecodeKernels: Bool
    private(set) var offset = 0
    let isTrimmable = false
    private var keys: MLXArray?
    private var values: MLXArray?
    private var convolution = [MLXArray?](repeating: nil, count: 4)
    private var verificationStart: Int?
    private var verificationKeys: MLXArray?
    private var verificationValues: MLXArray?
    private var verificationConvolution = [MLXArray?](repeating: nil, count: 4)
    init(window: Int?, useDecodeKernels: Bool) {
        maxSize = window
        self.useDecodeKernels = useDecodeKernels
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let allKeys = self.keys.map { concatenated([$0, keys], axis: 2) } ?? keys
        let allValues = self.values.map { concatenated([$0, values], axis: 2) } ?? values
        if verificationStart != nil {
            verificationKeys = allKeys
            verificationValues = allValues
        }
        let size = allKeys.dim(2)
        let start = max(0, size - (maxSize ?? size))
        self.keys = start == 0 ? allKeys : contiguous(allKeys[0..., 0..., start..., 0...])
        self.values = start == 0 ? allValues : contiguous(allValues[0..., 0..., start..., 0...])
        offset += keys.dim(2)
        return (allKeys, allValues)
    }

    func convolutionInput(_ index: Int, _ x: MLXArray, kernel: Int) -> MLXArray {
        let history = convolution[index] ?? MLXArray.zeros([x.dim(0), kernel-1, x.dim(2)])
        let context = concatenated([history, x], axis: 1)
        if verificationStart != nil { verificationConvolution[index] = context }
        convolution[index] = contiguous(context[0..., (context.dim(1)-kernel+1)..., 0...])
        return context
    }

    func advanceConvolution(_ index: Int, _ x: MLXArray, weight: MLXArray, taps: Int) -> MLXArray? {
        guard useDecodeKernels, verificationStart == nil, taps == 4, x.dim(0) == 1, x.dim(1) == 1 else {
            return nil
        }
        let channels = x.dim(2)
        let history = convolution[index] ?? MLXArray.zeros([1, 3, channels], dtype: .float32)
        let outputs = InklingShortConvolution.kernel(
            [x, history, weight, Int32(channels)],
            grid: (channels, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [x.shape, history.shape], outputDTypes: [.float32, .float32])
        convolution[index] = outputs[1]
        return outputs[0]
    }

    var state: [MLXArray] {
        get { [keys, values].compactMap { $0 } + convolution.compactMap { $0 } }
        set {
            precondition(newValue.isEmpty || newValue.count == 6)
            keys = newValue.first
            values = newValue.isEmpty ? nil : newValue[1]
            convolution = newValue.isEmpty ? Array(repeating: nil, count: 4) : newValue.suffix(4).map(Optional.some)
        }
    }

    var metaState: [String] {
        get { [String(offset)] }
        set { offset = newValue.first.flatMap(Int.init) ?? 0 }
    }
    func innerState() -> [MLXArray] { state }
    func trim(_ count: Int) -> Int { 0 }
    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n == 1 ? .none : .causal
    }

    func copy() -> any KVCache {
        let copy = InklingVisitCache(window: maxSize, useDecodeKernels: useDecodeKernels)
        copy.offset = offset
        // Updates assign new arrays, so a checkpoint can share the evaluated storage.
        copy.keys = keys
        copy.values = values
        copy.convolution = convolution
        return copy
    }

    func beginVerification() { verificationStart = offset }

    func finishVerification(keeping count: Int) {
        guard let start = verificationStart else { return }
        defer {
            verificationStart = nil
            verificationKeys = nil
            verificationValues = nil
            verificationConvolution = Array(repeating: nil, count: 4)
        }
        guard offset - start > count, let allKeys = verificationKeys, let allValues = verificationValues else { return }
        let end = allKeys.dim(2) - (offset - start - count)
        let first = max(0, end - (maxSize ?? end))
        keys = contiguous(allKeys[0..., 0..., first..<end, 0...])
        values = contiguous(allValues[0..., 0..., first..<end, 0...])
        for (index, context) in verificationConvolution.enumerated() {
            guard let context else { continue }
            let history = context.dim(1) - (offset - start)
            convolution[index] = contiguous(context[0..., count..<(count+history), 0...])
        }
        offset = start + count
        eval(state)
    }
}

private final class InklingKernel: Module {
    let weight: MLXArray
    init(channels: Int, kernel: Int) { weight = .zeros([channels, kernel, 1]) }
}

private enum InklingShortConvolution {
    static let kernel = MLXFast.metalKernel(
        name: "inkling_short_convolution_decode",
        inputNames: ["current", "history", "weights", "channels"],
        outputNames: ["mixed", "next_history"],
        source: """
        const uint c = thread_position_in_grid.x;
        if (c >= uint(channels)) return;
        const uint step = uint(channels);
        const float h0 = history[c];
        const float h1 = history[c + step];
        const float h2 = history[c + 2 * step];
        const float x = current[c];
        const uint w = 4 * c;
        mixed[c] = h0 * float(weights[w]) + h1 * float(weights[w + 1])
            + h2 * float(weights[w + 2]) + x * float(weights[w + 3]);
        next_history[c] = h1;
        next_history[c + step] = h2;
        next_history[c + 2 * step] = x;
        """)
}

private final class InklingConvolution: Module {
    let conv1d: InklingKernel
    let kernel: Int
    init(channels: Int, kernel: Int) {
        conv1d = InklingKernel(channels: channels, kernel: kernel)
        self.kernel = kernel
    }
    func callAsFunction(_ x: MLXArray, cache: InklingVisitCache, index: Int,
                        residual: MLXArray? = nil, output: DType? = nil) -> MLXArray {
        let xf = x.asType(.float32)
        let mixed = cache.advanceConvolution(index, xf, weight: conv1d.weight, taps: kernel)
            ?? MLX.conv1d(cache.convolutionInput(index, xf, kernel: kernel),
                          conv1d.weight.asType(.float32), groups: x.dim(-1))
        let rounded = ((mixed + xf) / sqrt(Float(kernel + 1))).asType(x.dtype)
        return (residual.map { rounded.asType(.float32) + $0.asType(.float32) } ?? rounded)
            .asType(output ?? x.dtype)
    }
}

private final class InklingDynamicConvolution: Module {
    @ModuleInfo(key: "weight_proj") var projection: Linear
    @ParameterInfo(key: "static_weight") var weight: MLXArray
    let heads: Int
    let kernel: Int
    init(_ c: InklingConfiguration, heads: Int, channels: Int) {
        self.heads = heads
        kernel = c.kernel
        _weight.wrappedValue = .zeros([kernel, channels])
        _projection.wrappedValue = Linear(c.hidden, heads * kernel, bias: false)
    }
    func callAsFunction(_ x: MLXArray, input: MLXArray, cache: InklingVisitCache, index: Int) -> MLXArray {
        let batch = x.dim(0), length = x.dim(1)
        let xf = x.asType(.float32)
        let context = cache.convolutionInput(index, xf, kernel: kernel)
        let dynamic = projection(input).asType(.float32).reshaped(batch, length, heads, 1, kernel)
        let weights = weight.T.reshaped(heads, -1, kernel) + dynamic
        var result = MLXArray.zeros([batch, length, heads, x.dim(2) / heads])
        for lag in 0..<kernel {
            let start = kernel - 1 - lag
            let values = context[0..., start..<(start+length), 0...].reshaped(result.shape)
            result = result + values * weights[.ellipsis, lag]
        }
        return ((result.reshaped(x.shape) + xf) / sqrt(Float(2 * kernel + 1))).asType(x.dtype)
    }
}

private final class InklingScale: Module {
    let scale: MLXArray
    init(_ shape: [Int]) { scale = .ones(shape) }
    func callAsFunction(_ x: MLXArray, limit: Float) -> MLXArray {
        inklingClip(x.asType(.float32) * scale.asType(.float32), limit: limit).asType(x.dtype)
    }
}

private func inklingClip(_ x: MLXArray, limit: Float) -> MLXArray {
    x * minimum(limit / (sqrt(sum(square(x), axis: -1, keepDims: true)) + 1e-6), 1)
}

private func inklingRMS(_ x: MLXArray, epsilon: Float) -> MLXArray {
    MLXFast.rmsNorm(x, weight: .ones([x.dim(-1)], dtype: x.dtype), eps: epsilon)
}

private final class InklingRelativeProjection: Module {
    let proj: MLXArray
    init(_ c: InklingConfiguration, extent: Int) { proj = .zeros([c.relativeDim, extent]) }
}

private final class InklingAttention: Module {
    @ModuleInfo(key: "q_proj") var q: Linear
    @ModuleInfo(key: "k_proj") var k: Linear
    @ModuleInfo(key: "v_proj") var v: Linear
    @ModuleInfo(key: "r_proj") var relative: Linear
    @ModuleInfo(key: "o_proj") var out: Linear
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "sink_proj") var sink: Linear
    @ModuleInfo(key: "k_sconv") var kConv: Module
    @ModuleInfo(key: "v_sconv") var vConv: Module
    let q_l2_clip: InklingScale
    let rel_l2_clip: InklingScale
    let rel_logits_proj: InklingRelativeProjection
    let c: InklingConfiguration
    let heads, kvHeads, dim, window, extent: Int

    init(_ c: InklingConfiguration, sliding: Bool) {
        self.c = c
        heads = sliding ? c.localHeads : c.heads
        kvHeads = sliding ? c.localKVHeads : c.kvHeads
        dim = sliding ? c.localHeadDim : c.headDim
        window = sliding ? c.window : 0
        extent = sliding ? c.window : c.relativeExtent
        _q.wrappedValue = Linear(c.hidden, heads * dim, bias: false)
        _k.wrappedValue = Linear(c.hidden, kvHeads * dim, bias: false)
        _v.wrappedValue = Linear(c.hidden, kvHeads * dim, bias: false)
        _relative.wrappedValue = Linear(c.hidden, heads * c.relativeDim, bias: false)
        _out.wrappedValue = Linear(heads * dim, c.hidden, bias: false)
        _gate.wrappedValue = Linear(c.hidden, heads * dim, bias: false)
        _sink.wrappedValue = Linear(c.hidden, heads, bias: false)
        _kConv.wrappedValue = sliding ? InklingConvolution(channels: kvHeads * dim, kernel: c.kernel)
            : InklingDynamicConvolution(c, heads: kvHeads, channels: kvHeads * dim)
        _vConv.wrappedValue = sliding ? InklingConvolution(channels: kvHeads * dim, kernel: c.kernel)
            : InklingDynamicConvolution(c, heads: kvHeads, channels: kvHeads * dim)
        q_l2_clip = InklingScale([heads, dim])
        rel_l2_clip = InklingScale([heads, c.relativeDim])
        rel_logits_proj = InklingRelativeProjection(c, extent: extent)
    }

    private func convolve(_ value: MLXArray, input: MLXArray, module: Module,
                          cache: InklingVisitCache, index: Int) -> MLXArray {
        if let staticConv = module as? InklingConvolution { return staticConv(value, cache: cache, index: index) }
        return (module as! InklingDynamicConvolution)(value, input: input, cache: cache, index: index)
    }

    func callAsFunction(_ query: MLXArray, key: MLXArray, value: MLXArray, cache: InklingVisitCache) -> MLXArray {
        let batch = query.dim(0), length = query.dim(1), dtype = query.dtype
        var qh = q_l2_clip(q(query).reshaped(batch, length, heads, dim), limit: c.qkClip)
        let kc = convolve(k(key), input: key, module: kConv, cache: cache, index: 0)
        let vc = convolve(v(value), input: value, module: vConv, cache: cache, index: 1)
        let kh = inklingClip(kc.reshaped(batch, length, kvHeads, dim).asType(.float32), limit: c.qkClip).asType(dtype)
        var vh = vc.reshaped(batch, length, kvHeads, dim)
        if c.normalizeValues { vh = inklingRMS(vh.asType(.float32), epsilon: c.epsilon).asType(dtype) }
        var rh = rel_l2_clip(relative(query).reshaped(batch, length, heads, c.relativeDim), limit: c.relativeClip)
        if window == 0 {
            let positions = MLXArray(Array((cache.offset+1)...(cache.offset+length))).asType(.float32)
            let scale = (1 + c.logAlpha * log(maximum(positions / c.logFloor, 1))).reshaped(1, length, 1, 1)
            qh = (qh.asType(.float32) * scale).asType(dtype)
            rh = (rh.asType(.float32) * scale).asType(dtype)
        }
        let (keys, values) = cache.update(keys: kh.transposed(0, 2, 1, 3), values: vh.transposed(0, 2, 1, 3))
        let count = keys.dim(2)
        let qp = MLXArray(Array((count-length)..<count)).expandedDimensions(axis: 1)
        let kp = MLXArray(Array(0..<count))
        let distance = qp - kp
        let index = broadcast(clip(distance, min: 0, max: extent-1).reshaped(1, 1, length, count),
                              to: [batch, heads, length, count])
        let rel = matmul(rh.asType(.float32), rel_logits_proj.proj.asType(.float32))
            .transposed(0, 2, 1, 3)
        var bias = which(distance .>= extent, 0, takeAlong(rel, index, axis: -1))
        bias = which(distance .< 0, -1e30, bias)
        if window > 0 { bias = which(distance .>= window, -1e30, bias) }
        let mask = concatenated([bias.asType(dtype), sink(query).transposed(0, 2, 1).expandedDimensions(axis: -1)], axis: -1)
        let zero = MLXArray.zeros([batch, kvHeads, 1, dim], dtype: dtype)
        let attention = MLXFast.scaledDotProductAttention(
            queries: qh.transposed(0, 2, 1, 3), keys: concatenated([keys, zero], axis: 2),
            values: concatenated([values, zero], axis: 2), scale: pow(Float(dim), -0.5), mask: .array(mask))
        let gated = attention.transposed(0, 2, 1, 3).reshaped(batch, length, -1).asType(.float32)
            * MLX.sigmoid(gate(query).asType(.float32))
        return out(gated.asType(dtype))
    }
}

private final class InklingRouter: Module {
    let weight: MLXArray
    let e_score_correction_bias: MLXArray
    init(_ c: InklingConfiguration) {
        weight = .zeros([c.experts, c.hidden])
        e_score_correction_bias = .zeros([c.experts])
    }
}

private final class InklingExpertBank: Module {
    @ModuleInfo(key: "gate_up_proj") var gateUp: SwitchLinear
    @ModuleInfo(key: "down_proj") var down: SwitchLinear
    init(_ c: InklingConfiguration) {
        _gateUp.wrappedValue = SwitchLinear(inputDims: c.hidden, outputDims: 2*c.intermediate, numExperts: c.experts, bias: false)
        _down.wrappedValue = SwitchLinear(inputDims: c.intermediate, outputDims: c.hidden, numExperts: c.experts, bias: false)
    }
}

private final class InklingMoE: Module {
    let gate: InklingRouter
    let experts: InklingExpertBank
    let c: InklingConfiguration
    init(_ c: InklingConfiguration) {
        self.c = c
        gate = InklingRouter(c)
        experts = InklingExpertBank(c)
    }
    private func activation(_ projected: MLXArray, dtype: DType, fused: Bool) -> MLXArray {
        if fused {
            let shape = Array(projected.shape.dropLast()) + [c.intermediate]
            let elements = projected.size / 2
            return InklingExpertActivation.kernel(
                [projected, c.gateCap, c.upCap, Int32(elements)],
                template: [("T", dtype)], grid: (elements, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [shape], outputDTypes: [dtype])[0]
        }
        let pairs = projected.reshaped(Array(projected.shape.dropLast()) + [c.intermediate, 2])
        let gate = pairs[.ellipsis, 0].asType(.float32)
        let up = pairs[.ellipsis, 1].asType(.float32)
        return (tanh(gate / c.gateCap) * c.gateCap * MLX.sigmoid(gate) * tanh(up / c.upCap) * c.upCap).asType(dtype)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let scores = MLX.sigmoid(matmul(x.asType(.float32), gate.weight.asType(.float32).T))
        let ranked = scores + gate.e_score_correction_bias.asType(.float32)
        let indices = stopGradient(argPartition(-ranked, kth: c.active-1, axis: -1)[.ellipsis, ..<c.active])
        let selected = takeAlong(scores, indices, axis: -1)
        let weights = selected / (sum(selected, axis: -1, keepDims: true) + 1e-20) * c.routeScale
        let input = x.expandedDimensions(axis: -2).expandedDimensions(axis: -2)
        let output: MLXArray
        if let gate = experts.gateUp as? PagedGraphLinear, let down = experts.down as? PagedGraphLinear,
           !gate.store.reference {
            guard gate.store.failure == nil else { return .zeros(x.shape, dtype: x.dtype) }
            do {
                output = try gate.store.projectInkling(input, indices: indices, gate: gate.projection, down: down.projection) {
                    activation($0, dtype: x.dtype, fused: x.dim(1) <= 2)
                }
            } catch {
                gate.store.failure = error
                return .zeros(x.shape, dtype: x.dtype)
            }
        } else {
            let projected = experts.gateUp(input, indices)
            output = experts.down(activation(projected, dtype: x.dtype, fused: false), indices)
        }
        return sum(output.squeezed(axis: -2).asType(.float32) * weights.expandedDimensions(axis: -1), axis: -2).asType(x.dtype)
    }
}

private enum InklingExpertActivation {
    static let kernel = MLXFast.metalKernel(
        name: "inkling_expert_activation",
        inputNames: ["pairs", "gate_cap", "up_cap", "length"], outputNames: ["result"],
        source: """
        const uint i = thread_position_in_grid.x;
        if (i >= uint(length)) return;
        const float gate = float(pairs[2 * i]);
        const float up = float(pairs[2 * i + 1]);
        const float gate_value = metal::precise::tanh(gate / gate_cap) * gate_cap;
        const float tail = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
        const float sigmoid = gate < 0 ? tail : 1.0f - tail;
        result[i] = T(gate_value * sigmoid * metal::precise::tanh(up / up_cap) * up_cap);
        """)
}

private final class InklingResidual: Module {
    let query: MLXArray
    let normalize: Bool
    init(_ c: InklingConfiguration, queries: Int = 1) {
        query = .zeros(queries == 1 ? [c.hidden] : [queries, c.hidden])
        normalize = c.normalizeResidual
    }
    func callAsFunction(_ blocks: [MLXArray], _ partial: MLXArray) -> MLXArray {
        let states = stacked(blocks + [partial], axis: -2).asType(.float32)
        let keys = inklingRMS(states, epsilon: 1e-6)
        let scores = matmul(keys, query.asType(.float32).reshaped(-1, states.dim(-1)).T)
            * pow(Float(states.dim(-1)), -0.5)
        return matmul(softmax(scores, axis: -2).swappedAxes(-1, -2), normalize ? keys : states)
    }
}

private final class InklingMessageGate: Module {
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "forget_gate_proj") var forget: Linear
    @ModuleInfo(key: "message_gate_proj") var gain: Linear
    let epsilon: Float
    init(_ c: InklingConfiguration) {
        epsilon = c.epsilon
        _down.wrappedValue = Linear(2*c.hidden, c.rank, bias: false)
        _forget.wrappedValue = Linear(c.rank, c.hidden, bias: false)
        _gain.wrappedValue = Linear(c.rank, c.hidden, bias: false)
    }
    func callAsFunction(_ x: MLXArray, _ message: MLXArray) -> MLXArray {
        let pair = concatenated([x, message].map { inklingRMS($0, epsilon: epsilon) }, axis: -1)
        let hidden = down(pair.asType(down.weight.dtype)).asType(.float32)
        let f = matmul(hidden, forget.weight.asType(.float32).T)
        let g = matmul(hidden, gain.weight.asType(.float32).T)
        return (1 - tanh(f)) * x + tanh(g) * message
    }
}

private final class InklingLayer: Module {
    let self_attn: InklingAttention
    let mlp: InklingMoE
    let input_layernorm, q_input_layernorm, k_input_layernorm, v_input_layernorm: RMSNorm?
    let post_attention_layernorm: RMSNorm
    let attention_input: InklingResidual?
    let mlp_input: InklingResidual
    let post_attention_convolution, post_mlp_convolution: InklingConvolution
    let q_message_gate, k_message_gate, v_message_gate, mlp_message_gate: InklingMessageGate?
    let boundary: Bool
    init(_ c: InklingConfiguration, index: Int) {
        let sliding = c.local.contains(index)
        let loop = c.core.contains(index)
        func norm() -> RMSNorm { RMSNorm(dimensions: c.hidden, eps: c.epsilon) }
        boundary = index.isMultiple(of: c.block)
        self_attn = InklingAttention(c, sliding: sliding)
        mlp = InklingMoE(c)
        input_layernorm = sliding ? norm() : nil
        q_input_layernorm = sliding ? nil : norm()
        k_input_layernorm = sliding ? nil : norm()
        v_input_layernorm = sliding ? nil : norm()
        post_attention_layernorm = norm()
        attention_input = index == 0 ? nil : InklingResidual(c, queries: sliding ? 1 : 3)
        mlp_input = InklingResidual(c)
        post_attention_convolution = InklingConvolution(channels: c.hidden, kernel: c.kernel)
        post_mlp_convolution = InklingConvolution(channels: c.hidden, kernel: c.kernel)
        q_message_gate = loop ? InklingMessageGate(c) : nil
        k_message_gate = loop ? InklingMessageGate(c) : nil
        v_message_gate = loop ? InklingMessageGate(c) : nil
        mlp_message_gate = loop ? InklingMessageGate(c) : nil
    }
    func callAsFunction(_ x: MLXArray, blocks: inout [MLXArray], cache: InklingVisitCache, messages: MLXArray?) -> MLXArray {
        let mixed = attention_input?(blocks, x) ?? x.expandedDimensions(axis: -2)
        let q: MLXArray, k: MLXArray, v: MLXArray
        if let norm = input_layernorm, messages == nil {
            q = norm(mixed[.ellipsis, 0, 0...]).asType(x.dtype)
            k = q
            v = q
        } else {
            let norms = [q_input_layernorm, k_input_layernorm, v_input_layernorm].map { $0 ?? input_layernorm! }
            let gates = [q_message_gate, k_message_gate, v_message_gate]
            let inputs = (0..<3).map { i in
                let part = mixed[.ellipsis, min(i, mixed.dim(-2)-1), 0...]
                let combined = messages.map { gates[i]!(part, $0[.ellipsis, i, 0...]) } ?? part
                return norms[i](combined).asType(x.dtype)
            }
            (q, k, v) = (inputs[0], inputs[1], inputs[2])
        }
        let attention = self_attn(q, key: k, value: v, cache: cache)
        let residual = post_attention_convolution(attention, cache: cache, index: 2,
                                                  residual: boundary ? nil : x, output: .float32)
        if boundary { blocks.append(x) }
        var h = mlp_input(blocks, residual)[.ellipsis, 0, 0...]
        if let messages { h = mlp_message_gate!(h, messages[.ellipsis, 3, 0...]) }
        h = mlp(post_attention_layernorm(h).asType(x.dtype))
        return post_mlp_convolution(h, cache: cache, index: 3, residual: residual)
    }
}

private final class InklingMessageInput: Module {
    let query: MLXArray
    init(_ c: InklingConfiguration) { query = .zeros([c.core.count, 4, c.hidden]) }
}

private final class InklingText: Module {
    @ModuleInfo(key: "embed_tokens") var embedding: Embedding
    let embed_norm, norm: RMSNorm
    let layers: [InklingLayer]
    let final_input: InklingResidual
    let message_input: InklingMessageInput
    let c: InklingConfiguration
    init(_ c: InklingConfiguration) {
        self.c = c
        _embedding.wrappedValue = Embedding(embeddingCount: c.vocabulary, dimensions: c.hidden)
        embed_norm = RMSNorm(dimensions: c.hidden, eps: c.epsilon)
        norm = RMSNorm(dimensions: c.hidden, eps: c.epsilon)
        layers = (0..<c.layers).map { InklingLayer(c, index: $0) }
        final_input = InklingResidual(c)
        message_input = InklingMessageInput(c)
    }
    func callAsFunction(_ tokens: MLXArray, caches: [KVCache], capture: ((Int, MLXArray) -> Void)? = nil) -> MLXArray {
        var x = embed_norm(embedding(tokens))
        var blocks: [MLXArray] = [], preludeBlocks: [MLXArray] = []
        var prelude: MLXArray?, bank: MLXArray?
        for (visit, index) in c.visits.enumerated() {
            if index == c.core.lowerBound {
                if let prelude {
                    let states = stacked(Array(blocks.dropFirst(preludeBlocks.count+1)) + [x], axis: -2).asType(.float32)
                    bank = inklingRMS(states, epsilon: 1e-6)
                    x = prelude
                    blocks = preludeBlocks
                } else {
                    prelude = x
                    preludeBlocks = blocks
                }
            }
            var messages: MLXArray?
            if let bank, c.core.contains(index) {
                let q = message_input.query[index-c.core.lowerBound].asType(.float32)
                let scores = matmul(q, bank.swappedAxes(-1, -2)) * pow(Float(c.hidden), -0.5)
                messages = matmul(softmax(scores, axis: -1), bank)
            }
            capture?(visit, x)
            x = layers[index](x, blocks: &blocks, cache: caches[visit] as! InklingVisitCache, messages: messages)
        }
        let hidden = norm(final_input(blocks, x)[.ellipsis, 0, 0...]).asType(x.dtype)
        capture?(c.visits.count, hidden)
        return hidden
    }
}

private final class InklingBody: Module {
    let language_model: InklingText
    init(_ c: InklingConfiguration) { language_model = InklingText(c) }
}

final class InklingModel: Module, LLMModel {
    let c: InklingConfiguration
    var useDecodeKernels = false
    let vocabularySize: Int
    var loraLayers: [Module] { model.language_model.layers }
    private let model: InklingBody
    @ModuleInfo(key: "lm_head") private var head: Linear

    init(_ c: InklingConfiguration) {
        self.c = c
        vocabularySize = c.outputVocabulary
        model = InklingBody(c)
        _head.wrappedValue = Linear(c.hidden, c.vocabulary, bias: false)
    }
    func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        c.visits.map { InklingVisitCache(window: c.local.contains($0) ? c.window : nil, useDecodeKernels: useDecodeKernels) }
    }
    func setDecodeKernels(_ enabled: Bool, cache: [KVCache]) {
        useDecodeKernels = enabled
        for visit in cache { (visit as? InklingVisitCache)?.useDecodeKernels = enabled }
    }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { name, _ in
            !name.hasPrefix("mtp.") && !name.hasPrefix("model.mtp.") &&
            !name.hasPrefix("model.vision_tower.") && !name.hasPrefix("model.visual.") &&
            !name.hasPrefix("vision_tower.")
        }
    }
    func callAsFunction(_ tokens: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(tokens, cache: cache ?? (try! newCache(parameters: nil)), lastOnly: false)
    }
    func logits(_ tokens: MLXArray, cache: [KVCache], lastOnly: Bool) -> MLXArray {
        var h = model.language_model(tokens, caches: cache)
        if lastOnly { h = h[0..., (h.dim(1)-1)..., 0...] }
        return outputLogits(h)
    }
    func outputLogits(_ h: MLXArray) -> MLXArray {
        tanh(draftLogits(h) / c.logitCap) * c.logitCap
    }
    func draftLogits(_ h: MLXArray) -> MLXArray { head(h.asType(.float32))[.ellipsis, ..<vocabularySize] }
    func draftEmbedding(_ tokens: MLXArray) -> MLXArray {
        let text = model.language_model
        return text.embed_norm(text.embedding(tokens)).asType(.bfloat16)
    }
    func draftEvaluation(_ tokens: MLXArray, cache: [KVCache], lastOnly: Bool) -> (MLXArray, MLXArray) {
        var features = [MLXArray]()
        var hidden = model.language_model(tokens, caches: cache) { visit, value in
            if InklingDFlash.features.contains(visit) { features.append(value.asType(.bfloat16)) }
        }
        if lastOnly { hidden = hidden[0..., (hidden.dim(1)-1)..., 0...] }
        return (outputLogits(hidden), concatenated(features, axis: -1))
    }
    func beginVerification(_ cache: [KVCache]) {
        for visit in cache { (visit as! InklingVisitCache).beginVerification() }
    }
    func finishVerification(_ cache: [KVCache], keeping count: Int) {
        for visit in cache { (visit as! InklingVisitCache).finishVerification(keeping: count) }
    }
}
