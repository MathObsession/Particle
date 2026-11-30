import Foundation
import Metal
import MLX
import MLXNN
import ParticleModelLibrary
import Testing
@testable import ParticleMLXRuntime

private final class InklingTestBundleAnchor: NSObject {}

@Suite("Inkling 2", .serialized) @MainActor struct InklingTests {
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
    func packedMetalThreadsMatchAffineGather() throws {
        GPU.metallib = try MLXRuntimeResources.metallib(anchors: [Bundle(for: InklingTestBundleAnchor.self).bundleURL])
        let routes = MLXArray([Int32(2), 0, 1])
        for input in [1152, 2304] {
            let output = 32
            let matrix = MLXArray((0..<(3 * output * input)).map {
                Float(($0 * 71 + $0 / 139) % 313 - 156) / 256
            }).reshaped(3, output, input).asType(.bfloat16)
            let q = quantized(matrix, groupSize: 64, bits: 3)
            let bias = try #require(q.biases)
            var records = [String: ParticleV2Tensor]()
            var packed = [MLXArray]()
            for expert in [2, 0, 1] {
                var blob = Data()
                for (name, dtype, tensor) in [("weight", "U32", q.wq), ("scales", "BF16", q.scales), ("biases", "BF16", bias)] {
                    let data = tensor[expert].asData().data
                    records["q." + name] = .init(name: "q." + name, dtype: dtype, shape: tensor.shape,
                        file: "experts", offset: Int64(blob.count), bytes: Int64(data.count), layer: 0)
                    blob.append(data)
                }
                packed.append(MLXArray(blob, [blob.count], dtype: .uint8))
            }
            let projection = ParticleGraphPlan.Projection(path: "q", bank: 0, input: input, output: output,
                experts: 3, bits: 3, groupSize: 64, bias: false)
            let kernel = try #require(InklingPackedProjection(projection, records: records))
            let vectors = MLXArray((0..<(3 * input)).map {
                Float(($0 * 47 + $0 / 13) % 219 - 109) / 53
            }).reshaped(3, 1, input).asType(.bfloat16)
            let reference = gatherQuantizedMM(vectors, q.wq, scales: q.scales, biases: bias,
                rhsIndices: routes, transpose: true, groupSize: 64, bits: 3)
            let actual = kernel.apply(vectors, experts: packed, shared: false, shape: reference.shape)
            #expect(abs(reference.asType(.float32) - actual.asType(.float32)).max().item(Float.self) == 0)
        }
    }

    @Test func adjacentExpertReadsStayWithinOneIOChunk() {
        let bytes = 3_489_792
        #expect(GraphExpertStore.readRanges([0, 1, 2, 5, 6, 127], expertBytes: bytes) == [0..<2, 2..<3, 5..<7, 127..<128])
        #expect(GraphExpertStore.readRanges([], expertBytes: bytes).isEmpty)
    }
    @Test func draftBacksOffWhenVerificationIsSlower() {
        var policy=InklingDraftSpeed()
        #expect(!policy.ready)
        policy.recordSerial(seconds:1)
        policy.recordSerial(seconds:1)
        #expect(policy.ready)
        let good=policy.shouldStop(seconds:1.4,committed:2)
        let slow=policy.shouldStop(seconds:1.4,committed:1)
        #expect(!good)
        #expect(slow)
    }

    @Test func textFramingKeepsAnalysisAndToolsPrivate() throws {
        let controls = [
            "<|message_user|>": 100, "<|message_model|>": 101, "<|message_system|>": 102,
            "<|content_text|>": 103, "<|content_thinking|>": 104, "<|end_message|>": 105,
            "<|content_model_end_sampling|>": 106, "<|content_invoke_tool_json|>": 107
        ]
        let chat = try InklingChat(token: { controls[$0] }, encode: { $0 == "Thinking effort level: 0" ? [14] : [15] })
        let history = [["role": "system", "content": "system"], ["role": "user", "content": "question"]]
        let stable = try chat.prompt(history, budget: 0, generation: false)
        #expect(stable == [102, 103, 15, 105, 102, 103, 14, 105, 100, 103, 15, 105])
        #expect(try chat.prompt(history, budget: 0, generation: true) == stable + [101, 103])
        var reply = InklingReply(chat, instant: false)
        let sequence = [101, 104, 10, 11, 105, 101, 35, 107, 12, 105, 101, 103, 13, 105]
        for token in sequence { _ = reply.append(token, decode: { _ in "" }) }
        #expect(reply.analysisTokens == 2)
        #expect(reply.publicText { $0.map(String.init).joined(separator: ",") } == "13")
    }

    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
    func mixedPrecisionPackAndLoopCacheMatchResidentGraph() async throws {
        GPU.metallib = try MLXRuntimeResources.metallib(anchors: [Bundle(for: InklingTestBundleAnchor.self).bundleURL])
        let config = Data("""
        {
            "model_type":"inkling2_loop",
            "text_config":{
                "model_type":"inkling2_loop_text","hidden_size":64,"num_hidden_layers":3,
                "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":64,
                "unpadded_vocab_size":60,"n_routed_experts":4,"num_experts_per_tok":2,"intermediate_size":64,
                "swa_num_attention_heads":2,"swa_num_key_value_heads":1,"swa_head_dim":32,
                "d_rel":4,"rel_extent":4,"sliding_window_size":4,"sconv_kernel_size":4,
                "n_layers_per_attn_res_block":1,"model_max_length":4096,"local_layer_ids":[0,2],
                "n_shared_experts":0,"use_gate_bias":true,"q_bias":false,"o_bias":false,
                "rms_norm_eps":0.000001,"use_value_norm_no_gamma":true,"attn_res_normalize_values":true,
                "qk_l2_clip_threshold":22.627417,"rel_l2_clip_threshold":8.0,
                "mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"final_logit_softcapping":30.0,
                "route_scale":8.0,"log_scaling_n_floor":4,"log_scaling_alpha":0.1,
                "loop_config":{"core_start":1,"core_end":2,"gate_rank":8,"num_passes":3,"is_varloop":false}
            },
            "quantization":{
                "group_size":64,"bits":3,"mode":"affine","method":"rco","calibration":"wikitext",
                "model.language_model.embed_tokens":{"group_size":64,"bits":8,"mode":"affine"},
                "lm_head":{"group_size":64,"bits":8,"mode":"affine"}
            }
        }
        """.utf8)
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("particle-inkling-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let resident = InklingModel(try InklingConfiguration(config))
        let weights = resident.parameters().flattened().sorted { $0.0 < $1.0 }
        for (index, entry) in weights.enumerated() {
            let (name, array) = entry
            let values = (0..<array.size).map { Float(($0 * (index % 13 + 3) + index) % 251 - 125) / 2048 }
            let delta = MLXArray(values).reshaped(array.shape)
            let shifted = name.contains("norm.weight") || name.hasSuffix(".scale") ? delta + 1 : delta
            array._updateInternal(shifted.asType(.bfloat16))
        }
        quantize(model: resident, filter: { name, _ in
            if name.contains(".experts.") { return (groupSize: 64, bits: 3, mode: .affine) }
            if name == "lm_head" || name.hasSuffix(".embed_tokens") { return (groupSize: 64, bits: 8, mode: .affine) }
            return nil
        })
        try save(arrays: Dictionary(uniqueKeysWithValues: resident.parameters().flattened()),
                 url: root.appendingPathComponent("model.safetensors"))
        try config.write(to: root.appendingPathComponent("config.json"))
        try Data(#"{"model":{"type":"BPE"}}"#.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
        try Data("{}".utf8).write(to: root.appendingPathComponent("tokenizer_config.json"))
        try Data("<|message_model|><|content_text|><|content_thinking|><|end_message|>".utf8)
            .write(to: root.appendingPathComponent("chat_template.jinja"))
        let output = root.appendingPathComponent("fixture.particle")
        let testBundle = Bundle(for: InklingTestBundleAnchor.self).bundleURL
        var products = testBundle.deletingLastPathComponent()
        for _ in 0..<4 {
            if FileManager.default.isExecutableFile(atPath: products.appendingPathComponent("ParticleLibraryCLI").path) { break }
            products.deleteLastPathComponent()
        }
        let converter = Process()
        converter.executableURL = products.appendingPathComponent("ParticleLibraryCLI")
        converter.arguments = ["convert", "--graph", "--source", root.path, "--output", output.path]
        converter.standardOutput = FileHandle.nullDevice
        let errors = Pipe()
        converter.standardError = errors
        try converter.run()
        let diagnostics = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        converter.waitUntilExit()
        try #require(converter.terminationStatus == 0, Comment(rawValue: diagnostics))
        let streamed = try await CompiledGraphModel(path: output, slots: 2, activeExperts: 2, readWorkers: 1, cancellation: nil)
        let graph = try #require(streamed.reader.manifest.model.graph)
        #expect(graph.banks.count == 3)
        #expect(graph.cacheTypes.count == 5)
        #expect(graph.kvBytesPerToken == 768)
        #expect(graph.projections.allSatisfy { $0.bits == 3 })
        let ids = [11, 3, 25, 8, 2, 9]
        let tokenArray = MLXArray(ids).expandedDimensions(axis: 0)
        let expected = resident(tokenArray, cache: nil)[0, -1]
        let actual = try streamed.evaluate(ids)
        #expect(expected.shape == [60])
        #expect(abs(expected - actual).max().item(Float.self) < 0.025)
        #expect(streamed.expertReadBytes > 0)
        let reader = streamed.reader
        var pair = try reader.expert(layer: 0, expert: 0)
        pair.append(try reader.expert(layer: 0, expert: 1))
        #expect(try reader.expertRun(layer: 0, experts: 0..<2) == pair)
        #expect(throws: ModelLibraryError.self) { _ = try reader.expertRun(layer: 0, experts: 3..<5) }

        try streamed.reset()
        _ = try streamed.evaluate(Array(ids.dropLast()))
        let single = try streamed.evaluate([ids.last!])
        #expect(abs(expected - single).max().item(Float.self) < 0.025)

        try streamed.reset()
        _ = try streamed.evaluate(Array(ids.prefix(3)))
        streamed.saveCheckpoint()
        _ = try streamed.evaluate([17, 18, 19, 20, 21])
        #expect(try streamed.rewindForPrompt(ids) == 3)
        let restored = try streamed.evaluate(Array(ids.dropFirst(3)))
        #expect(abs(actual - restored).max().item(Float.self) < 0.025)

        let verificationCache=try resident.newCache(parameters:nil)
        func tokens(_ values: [Int]) -> MLXArray {MLXArray(values.map(Int32.init)).expandedDimensions(axis:0)}
        let prefix=resident(tokens(Array(ids.prefix(3))),cache:verificationCache)
        eval([prefix]+verificationCache.flatMap{$0.state})
        resident.beginVerification(verificationCache)
        let trial=resident(tokens([ids[3],17,18]),cache:verificationCache)
        eval([trial]+verificationCache.flatMap{$0.state})
        resident.finishVerification(verificationCache,keeping:1)
        #expect(verificationCache.allSatisfy{$0.offset == 4})
        let afterReject=resident(tokens(Array(ids.dropFirst(4))),cache:verificationCache)[0,-1]
        #expect(abs(expected-afterReject).max().item(Float.self) < 0.025)
    }
}
