import ParticleModelLibrary
import Tokenizers

/// Text-only rendering of Inkling's published chat template. The template's
/// generation block annotates training spans, and does not emit a reply prefix.
struct InklingChat {
    let user, assistant, system, text, thinking, end, stop: Int
    let privateControls: Set<Int>
    let encode: (String) -> [Int]

    init(tokenizer: any Tokenizer) throws {
        try self.init(token: { tokenizer.convertTokenToId($0) },
                      encode: { tokenizer.encode(text: $0, addSpecialTokens: false) })
    }

    init(token: (String) -> Int?, encode: @escaping (String) -> [Int]) throws {
        let names = ["message_user", "message_model", "message_system", "content_text",
                     "content_thinking", "end_message", "content_model_end_sampling"]
        let controls = names.compactMap { token("<|"+$0+"|>") }
        guard Set(controls).count == names.count else {
            throw ModelLibraryError.incompatible("The tokenizer is missing Inkling’s distinct message controls.")
        }
        (user, assistant, system, text, thinking, end, stop) =
            (controls[0], controls[1], controls[2], controls[3], controls[4], controls[5], controls[6])
        privateControls = Set(["message_user", "message_system", "message_tool", "content_image", "content_xml",
                               "content_tool_error", "content_invoke_tool_json", "content_invoke_tool_text"]
            .compactMap { token("<|"+$0+"|>") })
        self.encode = encode
    }

    var finalHeader: [Int] { [assistant, text] }

    func prompt(_ messages: [Message], budget: Int, generation: Bool) throws -> [Int] {
        let effort = budget == 0 ? "0" : budget < 0 ? "0.9" : "0.2"
        var result: [Int] = []
        var emittedEffort = false
        for message in messages {
            let role = message["role"] as? String
            if role != "system", !emittedEffort {
                result += [system, text] + encode("Thinking effort level: "+effort) + [end]
                emittedEffort = true
            }
            let content = message["content"] as? String ?? ""
            switch role {
            case "user": result += [user, text] + encode(content) + [end]
            case "assistant": result += finalHeader + encode(content) + [end, stop]
            case "system": result += [system, text] + encode(content) + [end]
            default: throw ModelLibraryError.invalid("Inkling Chat accepts system, user and assistant text.")
            }
        }
        if !emittedEffort { result += [system, text] + encode("Thinking effort level: "+effort) + [end] }
        if generation && budget == 0 { result += finalHeader }
        return result
    }
}

struct InklingReply {
    private enum Frame { case header, analysis, text, hidden }
    private var frame: Frame
    private let chat: InklingChat
    private var tokens: [Int] = []
    private var cleanHeader = true
    private(set) var analysisTokens = 0
    var isThinking: Bool { frame == .analysis }

    init(_ chat: InklingChat, instant: Bool) {
        self.chat = chat
        frame = instant ? .text : .header
    }

    mutating func append(_ token: Int, decode: ([Int]) -> String) -> String {
        switch token {
        case chat.assistant, chat.end, chat.stop:
            frame = .header
            cleanHeader = true
        case chat.text:
            frame = frame == .header && cleanHeader ? .text : .hidden
        case chat.thinking:
            frame = frame == .header ? .analysis : .hidden
        case _ where chat.privateControls.contains(token):
            frame = .hidden
        default:
            // Tool-addressed and unknown frames stay private in the chat worker.
            if frame == .header { cleanHeader = false }
            else if frame == .analysis { analysisTokens += 1 }
            else if frame == .text { tokens.append(token) }
        }
        return publicText(decode: decode)
    }

    func publicText(decode: ([Int]) -> String) -> String { decode(tokens) }
}
