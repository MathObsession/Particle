import MLX
import ParticleModelLibrary

/// Single-row affine 3-bit matrix-vector products over the original pack buffers.
/// The reduction order follows the MLX affine gather QMV kernel (Apple, MIT).
struct InklingPackedProjection {
    let input: Int
    let output: Int
    let offsets: MLXArray

    init?(_ projection: ParticleGraphPlan.Projection, records: [String: ParticleV2Tensor]) {
        let input = projection.input, output = projection.output
        guard projection.mode == "affine", projection.bits == 3, projection.groupSize == 64,
              !projection.bias, input > 0, input.isMultiple(of: 64), !input.isMultiple(of: 512),
              output >= 8, output.isMultiple(of: 8) else { return nil }
        var offsets = [Int32]()
        for (suffix, dtype, columns, width) in [
            (".weight", "U32", input * 3 / 32, 4),
            (".scales", "BF16", input / 64, 2),
            (".biases", "BF16", input / 64, 2),
        ] {
            guard let tensor = records[projection.path + suffix], tensor.layer == projection.bank, tensor.dtype == dtype,
                  tensor.shape == [projection.experts, output, columns],
                  tensor.bytes == Int64(output) * Int64(columns) * Int64(width),
                  tensor.offset.isMultiple(of: Int64(width)), let offset = Int32(exactly: tensor.offset) else { return nil }
            offsets.append(offset)
        }
        self.input = input
        self.output = output
        self.offsets = MLXArray(offsets)
    }

    func apply(_ vector: MLXArray, experts: [MLXArray], shared: Bool, shape: [Int]) -> MLXArray {
        let buffers = experts + Array(repeating: experts[0], count: 8 - experts.count)
        let args: [any ScalarOrArray] = buffers + [vector, offsets]
        return Self.kernel(args,
            template: [("K", input), ("N", output), ("SHARED", shared)],
            grid: (64, output / 8, experts.count), threadGroup: (64, 1, 1),
            outputShapes: [shape], outputDTypes: [.bfloat16])[0]
    }

    private static let kernel = MLXFast.metalKernel(
        name: "inkling_packed_affine_qmv",
        inputNames: (0..<8).map { "expert" + String($0) } + ["vector", "offsets"],
        outputNames: ["result"],
        source: """
        const uint expert = threadgroup_position_in_grid.z;
        const device uchar* packed = expert0;
        switch (expert) {
            case 1: packed = expert1; break;
            case 2: packed = expert2; break;
            case 3: packed = expert3; break;
            case 4: packed = expert4; break;
            case 5: packed = expert5; break;
            case 6: packed = expert6; break;
            case 7: packed = expert7; break;
        }
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
        const device uchar* weights = packed + offsets[0];
        const device bfloat16_t* scales = (const device bfloat16_t*)(packed + offsets[1]);
        const device bfloat16_t* biases = (const device bfloat16_t*)(packed + offsets[2]);
        const device bfloat16_t* input = vector + (SHARED ? 0 : expert * K);
        float accum[4] = {0, 0, 0, 0};
        for (uint start = lane * 8; start < K; start += 256) {
            const device bfloat16_t* x = input + start;
            // MLX sums the input group in its native type before adding the affine bias.
            const float sum = x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7];
            const float a0 = float(x[0]);
            const float a1 = float(x[1]) / 8.0f;
            const float a2 = float(x[2]) / 64.0f;
            const float a3 = float(x[3]) / 2.0f;
            const float a4 = float(x[4]) / 16.0f;
            const float a5 = float(x[5]) / 128.0f;
            const float a6 = float(x[6]) / 4.0f;
            const float a7 = float(x[7]) / 32.0f;
            for (uint i = 0; i < 4; ++i) {
                const device uchar* w = weights + (row + i) * (K * 3 / 8) + start * 3 / 8;
                const uint group = (row + i) * (K / 64) + start / 64;
                float dot = 0;
                dot += (w[0] & 0x07) * a0;
                dot += (w[0] & 0x38) * a1;
                dot += (w[0] & 0xc0) * a2;
                dot += (w[1] & 0x01) * (a2 * 256.0f);
                dot += (w[1] & 0x0e) * a3;
                dot += (w[1] & 0x70) * a4;
                dot += (w[1] & 0x80) * a5;
                dot += (w[2] & 0x03) * (a5 * 256.0f);
                dot += (w[2] & 0x1c) * a6;
                dot += (w[2] & 0xe0) * a7;
                const float affine = float(scales[group]) * dot + sum * float(biases[group]);
                accum[i] += affine;
            }
        }
        for (uint i = 0; i < 4; ++i) {
            const float total = simd_sum(accum[i]);
            if (lane == 0) result[expert * N + row + i] = bfloat16_t(total);
        }
        """)
}
