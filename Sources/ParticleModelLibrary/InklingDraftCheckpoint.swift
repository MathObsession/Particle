import CryptoKit
import Foundation

/// The public DFlash2 companion for the pinned Inkling MLX checkpoint.
public enum InklingDraftCheckpoint {
    public static let bytes = 989_975_616
    public static let sha256 = "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee"
    private static let source = URL(string: "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/4f9088ea66c21f2b99ed657d1941c306b03e84d2/model.safetensors")!

    public static func supports(_ model: ModelDescriptor) -> Bool {
        model.graph?.modelType == "inkling2_loop" &&
        model.provenance.repository == ModelCatalog.inklingRepository &&
        model.provenance.revision == ModelCatalog.inklingRevision
    }

    public static func location(in models: URL) -> URL {
        models.appendingPathComponent("Drafts/Inkling-2-Mini-DFlash2.safetensors")
    }

    public static func validateSize(_ file: URL) throws {
        let values = try file.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey])
        guard values.isSymbolicLink != true, values.isRegularFile == true, values.fileSize == bytes else {
            throw ModelLibraryError.incompatible("DFlash2 requires the pinned Inco AI checkpoint in safetensors format.")
        }
    }

    public static func verify(_ file: FileHandle, cancelled: () -> Bool = { false }) throws {
        var digest = SHA256()
        var length = 0
        while true {
            try Task.checkCancellation()
            if cancelled() { throw CancellationError() }
            let count = try autoreleasepool {
                guard let data = try file.read(upToCount: 4 * 1024 * 1024), !data.isEmpty else { return 0 }
                guard data.count <= bytes - length else { throw ModelLibraryError.checksum("Inkling DFlash2") }
                digest.update(data: data)
                return data.count
            }
            if count == 0 { break }
            length += count
        }
        guard length == bytes, digest.finalize().map({ String(format: "%02x", $0) }).joined() == sha256 else {
            throw ModelLibraryError.checksum("Inkling DFlash2")
        }
    }

    /// Stage one bounded range at a time and publish only the complete verified artifact.
    @concurrent public static func install(at destination: URL) async throws {
        if (try? validateSize(destination)) != nil { return }
        let folder = destination.deletingLastPathComponent()
        let files = FileManager.default
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        let free = try folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        guard (free ?? bytes) >= bytes else {
            throw ModelLibraryError.invalid("DFlash2 needs about 1 GB of free storage.")
        }
        let partial = folder.appendingPathComponent(".draft-" + UUID().uuidString)
        guard files.createFile(atPath: partial.path, contents: nil, attributes: [.posixPermissions: 0o600]) else {
            throw ModelLibraryError.invalid("The DFlash2 download could not be staged.")
        }
        defer { try? files.removeItem(at: partial) }
        let file = try FileHandle(forUpdating: partial)
        defer { try? file.close() }
        let http = PublicHubHTTP()
        let chunk = 16 * 1024 * 1024
        for start in stride(from: 0, to: bytes, by: chunk) {
            try Task.checkCancellation()
            let end = min(bytes, start + chunk)
            let (data, _) = try await http.get(source, limit: chunk, range: Int64(start)..<Int64(end))
            try file.write(contentsOf: data)
        }
        try file.seek(toOffset: 0)
        try verify(file)
        try file.synchronize()
        try Task.checkCancellation()
        if files.fileExists(atPath: destination.path) {
            _ = try files.replaceItemAt(destination, withItemAt: partial)
        } else {
            try files.moveItem(at: partial, to: destination)
        }
    }
}
