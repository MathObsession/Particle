import Foundation
import CryptoKit
import Darwin
import ParticleFormat
import ParticleGGUF

public final class ParticleV2Reader: @unchecked Sendable {
    public let manifest: ParticleV2Manifest
    public let path: URL
    public let tensorIndex: [String:ParticleV2Tensor]
    private let expertBanks: [Int: ParticleV2Tensor]
    private let root: Int32
    public init(path: URL) throws {
        self.path = path
        let fd = open(path.path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)
        guard fd >= 0 else {throw ModelLibraryError.invalid("The Particle model folder is unavailable.")}
        var success = false;defer{if !success {close(fd)}}
        let data = try ParticleIO.data(root:fd,path:"manifest.json",limit:16*1024*1024)
        let manifest = try JSONDecoder().decode(ParticleV2Manifest.self,from:data);try manifest.validate()
        let receipt = try JSONDecoder().decode(ParticleInstallReceipt.self,from:ParticleIO.data(root:fd,path:"verified-install.json",limit:65_536))
        guard receipt.complete,receipt.manifestSHA256 == ParticleIO.hash(data) else {throw ModelLibraryError.invalid("The model receipt does not match its manifest.")}
        for (name,file) in manifest.files {
            let entry = try ParticleIO.openRelative(root:fd,path:name);defer{close(entry)}
            var st = stat();guard fstat(entry,&st) == 0,st.st_size == file.bytes else {throw ModelLibraryError.invalid("Model payload size mismatch: \(name).")}
        }
        self.manifest = manifest;tensorIndex = Dictionary(uniqueKeysWithValues:manifest.tensors.map{($0.name,$0)})
        expertBanks = Dictionary(grouping: manifest.tensors.filter { $0.layer != nil }, by: { $0.layer! }).compactMapValues { $0.first }
        root = fd;success = true
    }
    deinit {close(root)}
    public func verifyAll(progress: (String)->Void = {_ in}) throws {
        for (path,file) in manifest.files.sorted(by: {$0.key < $1.key}) {
            let fd = try ParticleIO.openRelative(root:root,path:path);defer{close(fd)}
            if let expected=manifest.expertHashes[path],let stride=manifest.tensors.first(where:{$0.file == path && $0.layer != nil})?.expertStride {
                var digest=SHA256()
                let bank=manifest.tensors.first(where:{$0.file == path})?.layer
                for expert in 0..<(bank.flatMap{manifest.model.graph?.banks[$0]} ?? manifest.model.experts) {
                    try Task.checkCancellation()
                    var data=Data(count:Int(stride))
                    try data.withUnsafeMutableBytes{try ParticleFileRange(descriptor:fd,offset:expert*Int(stride),count:Int(stride)).read(into:$0.baseAddress!)}
                    guard ParticleIO.hash(data) == expected[expert] else {throw ModelLibraryError.checksum("\(path), expert \(expert)")}
                    digest.update(data:data)
                }
                guard digest.finalize().map({String(format:"%02x",$0)}).joined() == file.sha256 else {throw ModelLibraryError.checksum(path)}
            } else {guard try ParticleIO.hashFile(descriptor:fd,size:Int(file.bytes)) == file.sha256 else {throw ModelLibraryError.checksum(path)}}
            progress(path)
        }
    }
    public func residentTensor(_ name: String) throws -> (ParticleV2Tensor,Data) {
        guard let tensor = tensorIndex[name],tensor.layer == nil,
              tensor.bytes <= (manifest.model.graph == nil ? 512*1024*1024 : min(Int64(2_147_483_648),Int64(ProcessInfo.processInfo.physicalMemory)/4)) else {throw ModelLibraryError.invalid("Missing or oversized resident tensor: \(name).")}
        let fd = try ParticleIO.openRelative(root:root,path:tensor.file);defer{close(fd)}
        var data = Data(count:Int(tensor.bytes))
        try data.withUnsafeMutableBytes {try ParticleFileRange(descriptor:fd,offset:Int(tensor.offset),count:Int(tensor.bytes)).read(into:$0.baseAddress!)}
        return (tensor,data)
    }
    public func verifyResidentFiles() throws {
        let expertFiles = Set(manifest.expertHashes.keys)
        for (name,file) in manifest.files where !expertFiles.contains(name) && name != "source-only.bin" {
            let fd = try ParticleIO.openRelative(root:root,path:name);defer{close(fd)}
            guard try ParticleIO.hashFile(descriptor:fd,size:Int(file.bytes)) == file.sha256 else {throw ModelLibraryError.checksum(name)}
        }
    }
    public func expert(layer: Int, expert: Int,cancelled:@Sendable ()->Bool = {false}) throws -> Data {
        guard expert >= 0, expert < Int.max else { throw ModelLibraryError.invalid("Invalid expert selection.") }
        return try expertRun(layer: layer, experts: expert..<(expert + 1), cancelled: cancelled)
    }

    /// Reads adjacent expert allocations with one bounded I/O request and verifies each allocation.
    public func expertRun(layer: Int, experts: Range<Int>, cancelled: @Sendable () -> Bool = { false }) throws -> Data {
        let count = manifest.model.graph?.banks[layer] ?? manifest.model.experts
        guard let tensor = expertBanks[layer], let stride = tensor.expertStride,
              stride > 0, stride <= (manifest.model.graph == nil ? 32 : 256) * 1024 * 1024,
              !experts.isEmpty, experts.lowerBound >= 0, experts.upperBound <= count,
              experts.count == 1 || Int64(experts.count) * stride <= 8 * 1024 * 1024,
              let expected = manifest.expertHashes[tensor.file], expected.count == count else {
            throw ModelLibraryError.invalid("Invalid expert selection.")
        }
        let fd = try ParticleIO.openRelative(root:root,path:tensor.file);defer{close(fd)}
        if cancelled() {throw CancellationError()}
        let size = Int(stride) * experts.count
        var data = Data(count: size)
        try data.withUnsafeMutableBytes {buffer in
            for offset in Swift.stride(from: 0, to: size, by: 8*1024*1024) {
                if cancelled() {throw CancellationError()}
                let bytes = min(8*1024*1024, size-offset)
                try ParticleFileRange(descriptor: fd, offset: experts.lowerBound*Int(stride)+offset, count: bytes)
                    .read(into: buffer.baseAddress!.advanced(by: offset))
            }
        }
        for (index, expert) in experts.enumerated() {
            if cancelled() { throw CancellationError() }
            let bytes = data[(index * Int(stride))..<((index + 1) * Int(stride))]
            guard ParticleIO.hash(bytes) == expected[expert] else {
                throw ModelLibraryError.checksum("\(tensor.file), expert \(expert)")
            }
        }
        return data
    }
}
