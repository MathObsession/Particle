import Foundation
import MLX
import MLXNN
import MLXLMCommon
import ParticleModelLibrary

private final class GraphReadTicket:@unchecked Sendable {
    private let condition=NSCondition()
    private var result:Result<Data,Error>?
    func finish(_ result:Result<Data,Error>) {condition.lock();self.result=result;condition.broadcast();condition.unlock()}
    func wait() throws -> Data {condition.lock();defer{condition.unlock()};while result == nil {condition.wait()};return try result!.get()}
}
/// The rewrite happens at the matrix operator, preserving the enclosing graph's
/// router, activation, bias, clamp, shared branches and reductions unchanged.
final class GraphExpertStore {
    struct Entry {
        let arrays: [String: MLXArray]
        let packed: MLXArray?
    }
    struct Lease {let selected:[Int];var consumed:Set<String>;let entries:[Int:Entry];let bytes:Int64}
    let reader:ParticleV2Reader
    let plan:ParticleGraphPlan
    let slots:Int
    let readWorkers:Int
    private let records: [Int: [ParticleV2Tensor]]
    private let pressure: ModelMemoryPressure?
    private let loopBanks: Range<Int>?
    private let packedExperts: Bool
    private let packedProjections: [String: InklingPackedProjection]
    private var loopPins = [Int: Set<Int>]()
    private var recentlyReadMiB: Double?
    private var turnReads: Int64 = 0
    private var turnAccesses = 0
    private var turnHits = 0
    private var recentHitRate = 0.0
    private var forwardRows = 0
    private var parallelReads = 1
    private var bankSlots = [Int: Int]()
    private var lastUsed = [Int: [Int: Int]]()
    private var repeatMisses = [Int: Int]()
    private var decodedRows = 0
    private(set) var loopHits = 0
    private(set) var combinedReads = 0
    private(set) var packedVisits = 0
    private var pressureLevel = ModelMemoryPressure.Level.normal
    private let readQueue=DispatchQueue(label:"app.particle.graph-demand-reads",qos:.userInitiated,attributes:.concurrent)
    private var pending=[String:GraphReadTicket]()
    private var accesses=0
    var cancellation:@Sendable ()->Bool = {false}
    var failure:Error?
    var reference=false
    var readBytes:Int64=0
    var hits=0
    private var entries=[Int:[Int:Entry]](),frequency=[Int:[Int:Int]](),leases=[Int:Lease]()
    init(reader:ParticleV2Reader,slots:Int,readWorkers:Int,loopBanks:Range<Int>?=nil) {
        self.reader=reader
        plan=reader.manifest.model.graph!
        self.slots=slots
        self.readWorkers=readWorkers
        self.loopBanks=loopBanks
        records=Dictionary(grouping:reader.manifest.tensors.filter{$0.layer != nil},by:{$0.layer!})
        pressure=plan.modelType == "inkling2_loop" ? ModelMemoryPressure() : nil
        let mode = ProcessInfo.processInfo.environment["PARTICLE_INKLING_METAL_EXPERTS"]
        let enabled = loopBanks != nil && mode != "0"
        let layouts = enabled ? plan.projections.compactMap { projection in
            InklingPackedProjection(projection, records: reader.tensorIndex).map { (projection.path, $0) }
        } : []
        packedExperts = enabled && layouts.count == plan.projections.count
        packedProjections = Dictionary(uniqueKeysWithValues: layouts)
        if packedExperts, slots >= 4, Set(records.values.compactMap { $0.first?.expertStride }).count == 1 {
            bankSlots = plan.banks.mapValues { min($0, slots) }
        }
    }
    var memoryUnderPressure: Bool { pressure.map { $0.level != .normal } ?? false }
    private var effectiveSlots: Int {
        switch pressureLevel {
        case .normal: slots
        case .warning: max(1, slots / 4)
        case .critical: 0
        }
    }
    private func capacity(for bank: Int) -> Int {
        pressureLevel == .normal ? bankSlots[bank] ?? slots : effectiveSlots
    }
    private func evict(bank: Int, keeping count: Int) {
        while (entries[bank]?.count ?? 0) > count,
              let victim = entries[bank]?.keys.min(by: { (frequency[bank]?[$0] ?? 0) < (frequency[bank]?[$1] ?? 0) }) {
            entries[bank]?[victim] = nil
            frequency[bank]?[victim] = nil
        }
    }
    func beginForward(rows: Int) {
        guard loopBanks != nil else { return }
        forwardRows = rows
        turnReads = readBytes
        turnAccesses = accesses
        turnHits = hits
        let limit = min(Memory.memoryLimit, Int(ProcessInfo.processInfo.physicalMemory / 2))
        let hasHeadroom = Memory.activeMemory < limit - min(limit, 384 * 1024 * 1024)
        let busy = (recentlyReadMiB ?? 128) >= 64 && recentHitRate < 0.8
        parallelReads = hasHeadroom && (rows > 2 || busy) ? readWorkers : 1
    }

    private func endForward() {
        if forwardRows == 1 {
            let bytes = Double(readBytes - turnReads) / 1_048_576
            recentlyReadMiB = recentlyReadMiB.map { $0 * 0.75 + bytes * 0.25 } ?? bytes
            let rate = Double(hits - turnHits) / Double(max(1, accesses - turnAccesses))
            recentHitRate = recentHitRate * 0.75 + rate * 0.25
            decodedRows += 1
            if decodedRows.isMultiple(of: 32) { rebalanceBanks() }
        }
        forwardRows = 0
        loopPins.removeAll(keepingCapacity: true)
    }

    private func rebalanceBanks() {
        defer { repeatMisses.removeAll(keepingCapacity: true) }
        guard pressureLevel == .normal, !bankSlots.isEmpty else { return }
        let scored = bankSlots.keys.sorted { lhs, rhs in
            let a = repeatMisses[lhs, default: 0], b = repeatMisses[rhs, default: 0]
            return a == b ? lhs < rhs : a > b
        }
        // Equal-sized expert slots move from low-reuse banks to banks with repeat misses.
        // Bound the amount moved at each sample and keep at least half the configured quota.
        for (recipient, donor) in zip(scored.prefix(scored.count / 2), scored.reversed()) {
            guard repeatMisses[recipient, default: 0] >= repeatMisses[donor, default: 0] + 8,
                  let available = bankSlots[donor], available > slots / 2,
                  let reserved = bankSlots[recipient], reserved < min(plan.banks[recipient] ?? slots, slots + slots / 2) else {
                continue
            }
            bankSlots[recipient] = reserved + 1
            bankSlots[donor] = available - 1
            evict(bank: donor, keeping: available - 1)
        }
    }

    private func cache(_ entry: Entry, bank: Int, expert: Int) {
        let capacity = capacity(for: bank)
        guard capacity > 0 else { return }
        if entries[bank, default: [:]].count >= capacity {
            let pinned = loopPins[bank] ?? []
            guard let victim = entries[bank]?.keys.filter({ !pinned.contains($0) }).min(by: {
                let lhs = frequency[bank]?[$0] ?? 0, rhs = frequency[bank]?[$1] ?? 0
                return lhs == rhs ? $0 < $1 : lhs < rhs
            }) else { return }
            entries[bank]?[victim] = nil
            frequency[bank]?[victim] = nil
        }
        entries[bank,default:[:]][expert] = entry
        frequency[bank,default:[:]][expert] = 1
    }

    private func makeEntry(bank: Int, data: Data) throws -> Entry {
        if packedExperts {
            return Entry(arrays: [:], packed: MLXArray(data, [data.count], dtype: .uint8))
        }
        var arrays = [String: MLXArray]()
        for record in records[bank] ?? [] {
            let start = data.startIndex + Int(record.offset)
            let bytes = data[start..<(start + Int(record.bytes))]
            arrays[record.name] = MLXArray(bytes, Array(record.shape.dropFirst()), dtype: try ExpertStore.dtype(record.dtype))
        }
        return Entry(arrays: arrays, packed: nil)
    }
    private func refreshPressure() throws {
        if let level=pressure?.level, level != pressureLevel {
            pressureLevel=level
            if level != .normal {
                loopPins.removeAll(keepingCapacity: true)
                for bank in Array(entries.keys) { evict(bank:bank,keeping:effectiveSlots) }
                Memory.clearCache()
            }
        }
        if pressureLevel == .critical { throw ModelLibraryError.memoryPressure }
    }
    private func prefetch(bank:Int,selected:[Int]) {
        guard pressureLevel == .normal else { return }
        for expert in selected where pending.count < readWorkers && entries[bank]?[expert] == nil {
            let key="\(bank):\(expert)";if pending[key] != nil {continue}
            let ticket=GraphReadTicket(),reader=reader,cancelled=cancellation;pending[key]=ticket
            readQueue.async{ticket.finish(Result{try reader.expert(layer:bank,expert:expert,cancelled:cancelled)})}
        }
    }
    private func load(bank:Int,expert:Int) throws -> Entry {
        if cancellation() {throw CancellationError()}
        accesses += 1
        if accesses.isMultiple(of:256) {for bank in frequency.keys {for expert in frequency[bank]!.keys {frequency[bank]![expert]=max(1,frequency[bank]![expert]!/2)}}}
        if let cached=entries[bank]?[expert] {frequency[bank,default:[:]][expert,default:0] += 1;hits += 1;return cached}
        let data=try pending.removeValue(forKey:"\(bank):\(expert)")?.wait() ?? reader.expert(layer:bank,expert:expert,cancelled:cancellation);readBytes += Int64(data.count)
        let entry=try makeEntry(bank:bank,data:data)
        if effectiveSlots > 0 {
            evict(bank:bank,keeping:effectiveSlots-1)
            entries[bank,default:[:]][expert]=entry
            frequency[bank,default:[:]][expert]=1
        }
        return entry
    }

    func projectInkling(_ input: MLXArray, indices: MLXArray, gate: ParticleGraphPlan.Projection,
                        down: ParticleGraphPlan.Projection, activation: (MLXArray) -> MLXArray) throws -> MLXArray {
        if cancellation() { throw CancellationError() }
        try refreshPressure()
        let bank = gate.bank
        let routes = indices.asType(.int32).asArray(Int32.self).map(Int.init)
        let selected = Array(Set(routes)).sorted()
        guard !selected.isEmpty, selected.allSatisfy({ (0..<gate.experts).contains($0) }),
              let stride = records[bank]?.first?.expertStride else {
            throw ModelLibraryError.invalid("The Inkling router selected an invalid expert.")
        }
        let budget = min(Int64(2_147_483_648), Int64(ProcessInfo.processInfo.physicalMemory) / 4)
        guard Int64(selected.count) * stride * 2 <= budget else {
            throw ModelLibraryError.invalid("Inkling expert selections exceed the staging budget.")
        }
        let pin = pressureLevel == .normal && forwardRows <= 2 && loopBanks?.contains(bank) == true
        var fetched = [Int: Entry]()
        for expert in selected {
            guard let entry = entries[bank]?[expert] else { continue }
            fetched[expert] = entry
            frequency[bank, default: [:]][expert, default: 0] += 1
            hits += 1
            if pin {
                if loopPins[bank, default: []].contains(expert) { loopHits += 1 }
                loopPins[bank, default: []].insert(expert)
            }
        }
        accesses += selected.count
        if accesses / 256 != (accesses - selected.count) / 256 {
            for key in Array(frequency.keys) {
                frequency[key] = frequency[key]?.mapValues { max(1, $0 / 2) }
            }
        }
        let misses = selected.filter { fetched[$0] == nil }
        if forwardRows == 1, !bankSlots.isEmpty {
            for expert in misses {
                if let prior = lastUsed[bank]?[expert], decodedRows - prior <= 24 {
                    repeatMisses[bank, default: 0] += 1
                }
            }
            for expert in selected { lastUsed[bank, default: [:]][expert] = decodedRows }
        }
        let ranges = Self.readRanges(misses, expertBytes: Int(stride))
        let width = pressureLevel == .normal ? parallelReads : 1
        for start in Swift.stride(from: 0, to: ranges.count, by: width) {
            let batch = ranges[start..<min(start + width, ranges.count)]
            let tickets: [GraphReadTicket] = batch.count > 1 ? batch.map { range in
                let ticket = GraphReadTicket(), reader = reader, cancelled = cancellation
                readQueue.async { ticket.finish(Result { try reader.expertRun(layer: bank, experts: range, cancelled: cancelled) }) }
                return ticket
            } : []
            // Drain all reads before allowing cancellation or propagating a failed checksum.
            defer { for ticket in tickets { _ = try? ticket.wait() } }
            for (index, range) in batch.enumerated() {
                let data = try tickets.isEmpty ? reader.expertRun(layer: bank, experts: range, cancelled: cancellation) : tickets[index].wait()
                readBytes += Int64(data.count)
                if range.count > 1 { combinedReads += 1 }
                for (offset, expert) in range.enumerated() {
                    let size = Int(stride), begin = offset * size
                    let entry = try makeEntry(bank: bank, data: data[begin..<(begin + size)])
                    fetched[expert] = entry
                    cache(entry, bank: bank, expert: expert)
                    if pin, entries[bank]?[expert] != nil { loopPins[bank, default: []].insert(expert) }
                }
            }
        }
        if packedExperts, input.size == gate.input, input.dtype == .bfloat16, routes.count <= 8,
           let gateLayout = packedProjections[gate.path], let downLayout = packedProjections[down.path] {
            let buffers = routes.compactMap { fetched[$0]?.packed }
            if buffers.count == routes.count {
                packedVisits += 1
                let middle = gateLayout.apply(input, experts: buffers, shared: true, shape: indices.shape + [1, gate.output])
                // The next layer's router materializes its input when SSD routes are needed.
                return downLayout.apply(activation(middle), experts: buffers, shared: false,
                                        shape: indices.shape + [1, down.output])
            }
        }
        let mapping = Dictionary(uniqueKeysWithValues: selected.enumerated().map { ($0.element, UInt32($0.offset)) })
        let compact = MLXArray(routes.map { mapping[$0]! }).reshaped(indices.shape)
        let middle = try multiply(input, indices: compact, projection: gate, selected: selected, entries: fetched, budget: budget)
        let result = try multiply(activation(middle), indices: compact, projection: down, selected: selected, entries: fetched, budget: budget)
        eval(result)
        return result
    }

    static func readRanges(_ experts: [Int], expertBytes: Int) -> [Range<Int>] {
        var ranges = [Range<Int>]()
        for expert in experts {
            if let last = ranges.last, last.upperBound == expert, (last.count + 1) * expertBytes <= 8 * 1024 * 1024 {
                ranges[ranges.count - 1] = last.lowerBound..<(expert + 1)
            } else {
                ranges.append(expert..<(expert + 1))
            }
        }
        return ranges
    }
    func project(_ x:MLXArray,indices:MLXArray,projection p:ParticleGraphPlan.Projection,sorted:Bool) throws -> MLXArray {
        if cancellation() {throw CancellationError()}
        try refreshPressure()
        let routes=indices.asType(.int32).asArray(Int32.self).map(Int.init),selected=Array(Set(routes)).sorted()
        guard !selected.isEmpty,selected.allSatisfy({(0..<p.experts).contains($0)}) else {throw ModelLibraryError.invalid("The graph router selected an out-of-range expert.")}
        guard let stride=records[p.bank]?.first?.expertStride else {
            throw ModelLibraryError.invalid("The compiled expert bank has no stride.")
        }
        let bytes=Int64(selected.count)*stride
        let budget=min(Int64(2_147_483_648),Int64(ProcessInfo.processInfo.physicalMemory)/4)
        guard bytes*2 <= budget else {throw ModelLibraryError.invalid("The graph's selected expert set exceeds its staging budget. Reduce the prompt chunk or active experts.")}
        if leases[p.bank]?.selected != selected || leases[p.bank]?.consumed.contains(p.path) == true {leases[p.bank]=nil}
        if leases[p.bank] == nil {
            // Every operation is evaluated before returning; evicting a staging
            // lease can cost another read but cannot invalidate a GPU consumer.
            while leases.values.reduce(Int64(0),{$0+$1.bytes})+bytes > budget/2,let victim=leases.keys.sorted().first {leases[victim]=nil}
            var fetched=[Int:Entry]();prefetch(bank:p.bank,selected:selected)
            for (index,expert) in selected.enumerated() {fetched[expert]=try load(bank:p.bank,expert:expert);prefetch(bank:p.bank,selected:Array(selected.dropFirst(index+1)))}
            leases[p.bank]=Lease(selected:selected,consumed:[],entries:fetched,bytes:bytes)
        }
        let held=leases[p.bank]!
        let mapping=Dictionary(uniqueKeysWithValues:selected.enumerated().map{($0.element,UInt32($0.offset))})
        let compact=MLXArray(routes.map{mapping[$0]!}).reshaped(indices.shape)
        let selectedIndices=reference ? indices : compact
        let sortedKernel=sorted && indices.size/max(1,p.experts) >= 4
        let result = try multiply(x, indices: selectedIndices, projection: p, selected: selected, entries: held.entries, budget: budget, sorted: sortedKernel)
        eval(result)
        leases[p.bank]?.consumed.insert(p.path)
        let paths=Set(plan.projections.filter{$0.bank == p.bank}.map(\.path))
        if leases[p.bank]?.consumed == paths {leases[p.bank]=nil}
        return result
    }

    private func multiply(_ x: MLXArray, indices: MLXArray, projection p: ParticleGraphPlan.Projection,
                          selected: [Int], entries: [Int: Entry], budget: Int64, sorted: Bool = false) throws -> MLXArray {
        func bank(_ suffix:String) throws -> MLXArray {
            let name = p.path + suffix
            let arrays = try selected.map { expert -> MLXArray in
                if let array = entries[expert]?.arrays[name] { return array }
                guard let packed = entries[expert]?.packed, let tensor = reader.tensorIndex[name] else {
                    throw ModelLibraryError.invalid("A compiled expert tensor is missing.")
                }
                let start = Int(tensor.offset)
                return packed[start..<(start + Int(tensor.bytes))].view(dtype: try ExpertStore.dtype(tensor.dtype))
                    .reshaped(Array(tensor.shape.dropFirst()))
            }
            if !reference {return stacked(arrays)}
            let size=arrays[0].nbytes*Int(p.experts)
            guard size <= Int(budget/2) else {throw ModelLibraryError.invalid("This diagnostic reference bank exceeds the bounded reference budget.")}
            let full=MLXArray.zeros([p.experts]+arrays[0].shape,dtype:arrays[0].dtype)
            full[MLXArray(selected.map(Int32.init))]=stacked(arrays);return full
        }
        let weights=try bank(".weight")
        var result:MLXArray
        if let bits=p.bits,let group=p.groupSize {
            result=try gatherQuantizedMM(x,weights,scales:bank(".scales"),biases:p.mode == "affine" ? bank(".biases") : nil,rhsIndices:indices,transpose:true,groupSize:group,bits:bits,mode:QuantizationMode(rawValue:p.mode)!,sortedIndices:sorted)
        } else {result=gatherMM(x,weights.swappedAxes(-1,-2),rhsIndices:indices)}
        if p.bias {let biases=try bank(".bias");result=result+biases[indices].expandedDimensions(axis:-2)}
        return result
    }
    func clearLeases() {leases.removeAll(keepingCapacity:true);for ticket in pending.values {if let data=try? ticket.wait(){readBytes += Int64(data.count)}};pending.removeAll(keepingCapacity:true);endForward()}
}
final class PagedGraphLinear:SwitchLinear {
    unowned let store:GraphExpertStore
    let projection:ParticleGraphPlan.Projection
    init(store:GraphExpertStore,projection:ParticleGraphPlan.Projection) {
        self.store=store;self.projection=projection
        super.init(inputDims:projection.input,outputDims:projection.output,numExperts:projection.experts,weight:MLXArray.zeros([1,1,1]),bias:nil)
    }
    override func items()->ModuleItems {ModuleItems(values:[:])}
    override func callAsFunction(_ x:MLXArray,_ indices:MLXArray,sortedIndices:Bool=false)->MLXArray {
        do {return try store.project(x,indices:indices,projection:projection,sorted:sortedIndices)}
        catch {store.failure=error;return MLXArray.zeros(indices.shape+[x.dim(-2),projection.output],dtype:x.dtype)}
    }
}
