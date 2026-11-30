import Foundation
import Darwin
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import ParticleModelLibrary
import ParticleCore

@MainActor protocol ParticleStreamedModel:AnyObject {
    var reader:ParticleV2Reader {get}
    var tokens:[Int] {get}
    var currentLogits:MLXArray? {get}
    var checkpointPosition:Int {get}
    var expertReadBytes:Int64 {get}
    func reset() throws
    func setReference(_ enabled:Bool)
    func setGatheredExecution(_ enabled:Bool)
    func rewindForPrompt(_ prompt:[Int]) throws -> Int
    func saveCheckpoint()
    func evaluate(_ input:[Int]) throws -> MLXArray
}
extension ChronosModel:ParticleStreamedModel {}

@MainActor final class CompiledGraphModel:ParticleStreamedModel {
    let reader:ParticleV2Reader
    let model:any LanguageModel
    let store:GraphExpertStore
    private var cache=[KVCache](),checkpoint=[Int:KVCache](),trimmed=Set<Int>()
    private(set) var checkpointPosition=0
    private(set) var tokens=[Int]()
    private(set) var currentLogits:MLXArray?
    private var checkpointLogits:MLXArray?
    private var rowLimit=128
    private var draft: InklingDFlash?
    private var draftSource: URL?
    private var pendingFeatures: MLXArray?
    private var draftSpeed=InklingDraftSpeed()
    private let maxProposals = ProcessInfo.processInfo.physicalMemory <= 8 * 1024 * 1024 * 1024 ? 1 : 2
    private(set) var draftBackoff: String?
    private struct Verification {
        let proposals: [Int]
        let logits, features: MLXArray
        let started: TimeInterval
        var accepted = 0
    }
    private var verification: Verification?
    private(set) var draftProposals = 0
    private(set) var draftAccepted = 0
    var expertReadBytes:Int64 {store.readBytes}
    init(path:URL,slots:Int,activeExperts:Int,readWorkers:Int,cancellation:ParticleCancellation?) async throws {
        reader=try ParticleV2Reader(path:path)
        guard let plan=reader.manifest.model.graph,reader.manifest.versionMajor == 3,reader.manifest.model.expertRange.contains(activeExperts) else {throw ModelLibraryError.invalid("The graph pack has no valid execution contract or expert preference.")}
        try plan.validate()
        let config=try ArchitectureRegistry.boundedData(path.appendingPathComponent("config.json"),limit:1_048_576)
        guard plan.configurationSHA256 == ParticleGraphPlan.digest(config) else {throw ModelLibraryError.checksum("Graph configuration")}
        let headers=reader.manifest.tensors.map{t in SafetensorRecord(name:t.name,dtype:t.dtype,shape:t.shape,offset:0,bytes:t.bytes*Int64(t.layer.flatMap{plan.banks[$0]} ?? 1))}
        guard plan.tensorsSHA256 == (try ParticleGraphPlan.tensorDigest(headers)) else {throw ModelLibraryError.checksum("Graph tensor inventory")}
        let strides=Dictionary(grouping:reader.manifest.tensors.filter{$0.layer != nil},by:{$0.layer!}).values.compactMap{$0.first?.expertStride}
        let common=reader.manifest.tensors.filter{$0.layer == nil && !(plan.archivedTensors ?? []).contains($0.name)}.reduce(Int64(0)){$0+$1.bytes}
        let memory=Int64(ProcessInfo.processInfo.physicalMemory)
        guard common+Dictionary(grouping:reader.manifest.tensors.filter{$0.layer != nil},by:{$0.layer!}).reduce(Int64(0)){sum,pair in sum+(pair.value.first?.expertStride ?? 0)*Int64(min(slots,plan.banks[pair.key] ?? slots))}+512*1024*1024 < memory*3/4 else {throw ModelLibraryError.incompatible("Resident graph weights and expert slots exceed this Mac's memory allowance. Choose fewer slots or a smaller model.")}
        let maximum=strides.max() ?? 1,budget=min(Int64(2_147_483_648),memory/4),capacity=Int(budget/(2*maximum))
        guard capacity >= activeExperts else {throw ModelLibraryError.incompatible("The graph's selected expert matrices exceed its staging budget.")}
        if capacity < (plan.banks.values.max() ?? 0) {rowLimit=max(1,min(128,capacity/activeExperts))}
        try reader.verifyResidentFiles()
        let (type,runtime,_)=try AutomaticGraphCompiler.configuration(config,experts:activeExperts,fields:plan.routingFields)
        guard type == plan.modelType,await ParticleGraphFactory.contains(type) else {throw ModelLibraryError.incompatible("The graph backend is unavailable in this engine version.")}
        MLX.compile(enable:false)
        model=try await ParticleGraphFactory.create(runtime,type:type)
        if let inkling = model as? InklingModel {
            rowLimit = min(rowLimit, 16)
            inkling.useDecodeKernels = true
        }
        let boundedReaders=min(readWorkers,max(1,Int(min(memory/16,Int64(512*1024*1024))/maximum)))
        store=GraphExpertStore(reader:reader,slots:slots,readWorkers:boundedReaders,loopBanks:(model as? InklingModel)?.c.core);store.cancellation={cancellation?.isCancelled ?? false}
        let modules=Dictionary(uniqueKeysWithValues:model.namedModules())
        var replacements=[(String,Module)]()
        for projection in plan.projections {
            guard let module=modules[projection.path],module is SwitchLinear,let weight=module.parameters().flattened().first(where:{$0.0 == "weight"})?.1,
                  weight.shape == [projection.experts,projection.output,projection.input] else {throw ModelLibraryError.invalid("The compiled projection differs from the bundled backend graph.")}
            replacements.append((projection.path,PagedGraphLinear(store:store,projection:projection)))
        }
        // MLX recurses into module arrays only when every visited slot is a
        // dictionary. Preserve untouched dense layers as empty updates instead
        // of .none holes, without trying to replace immutable norm modules.
        func filled(_ item:NestedItem<String,Module>)->NestedItem<String,Module> {
            switch item {
            case .dictionary(let values):return .dictionary(values.mapValues(filled))
            case .array(let values):
                let recursive=values.contains{if case .dictionary=$0 {return true};return false}
                return .array(values.map{value in if recursive,case .none=value {return .dictionary([:])};return filled(value)})
            default:return item
            }
        }
        let update:ModuleChildren = .unflattened(replacements)
        try model.update(modules:ModuleChildren(values:Dictionary(uniqueKeysWithValues:update.keys.map{($0,filled(update[$0]!))})),verify:.none)
        var weights=[String:MLXArray]()
        for tensor in reader.manifest.tensors where tensor.layer == nil && !(plan.archivedTensors ?? []).contains(tensor.name) {let (_,data)=try reader.residentTensor(tensor.name);weights[tensor.name]=MLXArray(data,tensor.shape,dtype:try ExpertStore.dtype(tensor.dtype))}
        weights=model.sanitize(weights:weights)
        let base=try JSONDecoder().decode(BaseConfiguration.self,from:runtime)
        quantize(model:model,filter:{name,_ -> (groupSize:Int,bits:Int,mode:QuantizationMode)? in
            guard weights[name+".scales"] != nil else{return nil}
            return (base.perLayerQuantization?.quantization(layer:name) ?? (base.perLayerQuantization == nil ? base.quantization : nil))?.asTuple
        })
        try model.update(parameters:.unflattened(weights),verify:.all)
        eval(model.parameters());try model.prepare();cache=try model.newCache(parameters:nil)
    }
    func reset() throws {
        verification=nil;draft?.reset();pendingFeatures=nil
        cache=try model.newCache(parameters:nil);tokens=[];checkpoint=[:];trimmed=[];checkpointPosition=0;currentLogits=nil;checkpointLogits=nil;store.failure=nil;store.clearLeases()
    }
    func configureDraft(_ path: URL) throws {
        guard let inkling=model as? InklingModel, inkling.c.hidden == 2304, inkling.c.visits.count == 48,
              InklingDraftCheckpoint.supports(reader.manifest.model) else {
            throw ModelLibraryError.incompatible("DFlash2 is supported with the pinned Inkling 2 Mini target.")
        }
        try InklingDraftCheckpoint.validateSize(path)
        draftSource=path
    }
    func setReference(_ enabled:Bool) {
        store.reference=enabled
        (model as? InklingModel)?.setDecodeKernels(!enabled,cache:cache + Array(checkpoint.values))
    }
    func setGatheredExecution(_ enabled:Bool) {}
    func saveCheckpoint() {
        trimmed=Set(cache.indices.filter{cache[$0].isTrimmable})
        checkpoint=Dictionary(uniqueKeysWithValues:cache.enumerated().filter{!trimmed.contains($0.offset)}.map{($0.offset,$0.element.copy())})
        checkpointPosition=tokens.count;checkpointLogits=currentLogits
    }
    func rewindForPrompt(_ prompt:[Int]) throws -> Int {
        finishDraftRound()
        let common=zip(prompt,tokens).prefix(while:{$0 == $1}).count
        if common == tokens.count {return common}
        draft?.reset()
        pendingFeatures=nil
        if checkpointPosition > 0,common >= checkpointPosition {
            for (index,state) in checkpoint {cache[index]=state.copy()}
            for index in trimmed {
                let amount=cache[index].offset-checkpointPosition
                guard cache[index].isTrimmable,amount >= 0,cache[index].trim(amount) == amount else {try reset();return 0}
            }
            tokens=Array(tokens.prefix(checkpointPosition));currentLogits=checkpointLogits;return checkpointPosition
        }
        try reset();return 0
    }
    func evaluate(_ input:[Int]) throws -> MLXArray {
        guard !input.isEmpty,input.count <= 128 else {throw ModelLibraryError.invalid("Invalid graph prompt chunk.")}
        if draftSource != nil, store.memoryUnderPressure { stopDraft("macOS reported memory pressure") }
        if input.count > rowLimit {
            var last:MLXArray?;for start in stride(from:0,to:input.count,by:rowLimit) {last=try evaluate(Array(input[start..<min(input.count,start+rowLimit)]))};return last!
        }
        return try autoreleasepool {
            store.beginForward(rows:input.count)
            defer{store.clearLeases()}
            let ids=MLXArray(input.map(Int32.init)).expandedDimensions(axis:0)
            let output: MLXArray
            if draftSource != nil, let inkling=model as? InklingModel {
                let (logits, features)=inkling.draftEvaluation(ids,cache:cache,lastOnly:true)
                output=logits
                rememberFeatures(features)
            } else {
                output=(model as? InklingModel)?.logits(ids,cache:cache,lastOnly:true) ?? model(ids,cache:cache)
            }
            let last=output[0,-1]
            eval([last]+cache.flatMap{$0.state})
            if let error=store.failure {throw error}
            tokens+=input;currentLogits=last;return last
        }
    }

    private func rememberFeatures(_ features: MLXArray) {
        let combined=pendingFeatures.map { concatenated([$0,features],axis:1) } ?? features
        let first=max(0,combined.dim(1)-InklingDFlash.window)
        pendingFeatures=contiguous(combined[0...,first...,0...])
        eval(pendingFeatures!)
    }

    func finishDraftRound() {
        guard let round=verification, let inkling=model as? InklingModel else { return }
        let kept=round.accepted+1
        inkling.finishVerification(cache,keeping:kept)
        verification=nil
        if draftSpeed.shouldStop(seconds:ProcessInfo.processInfo.systemUptime-round.started,committed:kept) {
            stopDraft("verification did not improve on serial decoding enough")
        } else {
            rememberFeatures(round.features[0..., ..<kept, 0...])
        }
    }

    private func stopDraft(_ reason: String) {
        draftBackoff=reason
        draft=nil
        draftSource=nil
        pendingFeatures=nil
        Memory.cacheLimit = 96 * 1024 * 1024
        Memory.clearCache()
    }

    private func draftFits(loading: Bool) -> Bool {
        guard !store.memoryUnderPressure else {return false}
        let physical = ProcessInfo.processInfo.physicalMemory
        let reserve = (loading ? 768 : 512) * 1024 * 1024
        let limit = min(Memory.memoryLimit, Int(physical * 15 / 32))
        guard limit > reserve, Memory.activeMemory < limit-reserve else {return false}
        var info=task_vm_info_data_t()
        var count=mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<natural_t>.size)
        let status=withUnsafeMutablePointer(to:&info) {
            $0.withMemoryRebound(to:integer_t.self,capacity:Int(count)) {
                task_info(mach_task_self_,task_flavor_t(TASK_VM_INFO),$0,&count)
            }
        }
        return status == KERN_SUCCESS && info.phys_footprint < UInt64(limit-reserve)
    }

    /// The worker still samples the target once at every output position. An
    /// accepted proposal can reuse its verified row. A mismatch rolls back the
    /// uncommitted attention and convolution suffix before evaluating it.
    func evaluateNext(_ token: Int, remaining: Int) throws -> (logits: MLXArray, forwarded: Bool) {
        if var round=verification {
            if round.proposals[round.accepted] == token {
                draftAccepted += 1
                round.accepted += 1
                tokens.append(token)
                let row=round.logits[0,round.accepted]
                currentLogits=row
                verification=round
                if round.accepted == round.proposals.count {finishDraftRound()}
                return (row,false)
            }
            finishDraftRound()
        }
        if draftSource != nil && !draftSpeed.ready {
            let started=ProcessInfo.processInfo.systemUptime
            let logits=try evaluate([token])
            draftSpeed.recordSerial(seconds:ProcessInfo.processInfo.systemUptime-started)
            return (logits,true)
        }
        if let source=draftSource, remaining >= 2, pendingFeatures != nil {
            if !draftFits(loading:draft == nil) {stopDraft("memory headroom was too low")}
            else if draft == nil {
                do {
                    draft=try autoreleasepool { try InklingDFlash(source:source, cancelled:store.cancellation) }
                    Memory.clearCache()
                }
                catch is CancellationError { throw CancellationError() }
                catch {stopDraft("the draft could not be loaded: "+error.localizedDescription)}
            }
        }
        guard let draft, let inkling=model as? InklingModel, remaining >= 2, let features=pendingFeatures else {
            return (try evaluate([token]),true)
        }
        return try autoreleasepool {
            let started=ProcessInfo.processInfo.systemUptime
            defer {store.clearLeases()}
            draft.append(features:features,at:tokens.count-features.dim(1))
            pendingFeatures=nil
            let proposals=draft.propose(anchor:token,count:min(maxProposals,remaining-1),position:tokens.count,model:inkling)
            draftProposals += proposals.count
            let block=MLXArray(([token]+proposals).map(Int32.init)).expandedDimensions(axis:0)
            store.beginForward(rows:block.dim(1))
            inkling.beginVerification(cache)
            let (rows,captured)=inkling.draftEvaluation(block,cache:cache,lastOnly:false)
            eval([rows,captured]+cache.flatMap{$0.state})
            if let failure=store.failure {throw failure}
            verification=Verification(proposals:proposals,logits:rows,features:captured,started:started)
            let next=rows[0,0]
            tokens.append(token)
            currentLogits=next
            return (next,true)
        }
    }
}

/// Warm serial steps provide the comparison on this model, device and cache.
/// Stop after a costly zero-acceptance round or two slower rounds.
struct InklingDraftSpeed {
    private var total: TimeInterval=0
    private var samples=0
    private var slower=0
    var ready: Bool {samples >= 2}
    mutating func recordSerial(seconds: TimeInterval) {total += seconds;samples += 1}
    mutating func shouldStop(seconds: TimeInterval, committed: Int) -> Bool {
        guard ready else {return false}
        let cost=seconds/Double(committed)
        if cost >= (total/Double(samples))*0.9 {
            slower += 1
            return committed == 1 || slower >= 2
        }
        slower=0
        return false
    }
}
