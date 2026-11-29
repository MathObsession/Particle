import AppKit
import SwiftUI
import ParticleOneCore
import ParticleDesktopProtocol
import ParticleModelLibrary
import Combine

final class DesktopPipeReader: @unchecked Sendable {
    private let queue=DispatchQueue(label:"app.particleone.stream")
    private var decoder=DesktopLineDecoder()
    private let receive: @Sendable (Data)->Void
    init(receive: @escaping @Sendable (Data)->Void) { self.receive=receive }
    func accept(_ data: Data) { queue.async { [self] in do { for line in try decoder.append(data) { receive(line) } } catch { receive(Data("{\"event\":\"error\",\"message\":\"The model stream was interrupted. Reload the model.\"}".utf8)) } } }
}

@MainActor final class WorkspaceModel: ObservableObject {
    @Published var state=SavedWorkspace()
    @Published var workspaces=[WorkspaceSummary]()
    @Published var showNewWorkspace=false
    @Published var showMemory=false
    @Published var draft=""
    @Published var search=""
    @Published var busy=false
    @Published var loading=false
    @Published var connected=false
    @Published var status="Model offline"
    @Published var notice: String?
    @Published var pendingConversationDeletion:UUID?
    @Published var updateRestartPending=false
    @Published var showSettings=false
    @Published var showSetup=false
    @Published var showModelLibrary=false
    @Published var rate: Double?
    @Published private(set) var inklingDraftStatus: String?
    @Published var contextUsed=0
    @Published var inputVerified: Bool?
    private var expectedInputFingerprint: String?
    @Published var prefillProgress=0.0
    @Published var diagnostics=[String]()
    @Published var codeMode=false
    let code=CodeWorkspaceModel()
    let updates=AppUpdater()
    let installer=ModelInstaller()
    let library: ModelLibraryStore
    var libraryInstallJob: UUID?
    var nativeLibraryProcess: Process?
    var nativeLibraryTask: Task<Void,Never>?
    var nativeLibrarySession = UUID()
    var nativeLibraryIntent: ModelInstallStage?
    private var libraryInstallObserver: AnyCancellable?
    let preview: Bool
    private(set) var directory: URL
    private var saveBlocked=false
    private var unloading=false
    private var expertReloadTask: Task<Void,Never>?
    private var worker: Process?
    private var input: FileHandle?
    private var outputReader: DesktopPipeReader?
    private var errorReader: DesktopPipeReader?
    private var currentReply: UUID?
    private var workerSession=UUID()
    private var workerCapabilities: DesktopCapabilities?
    private var inklingDraftDownload: Task<Void, Never>?
    var settings: OneSettings { state.settings }
    var selected: Conversation? { state.conversations.first{$0.id==state.selected} }
    var filtered: [Conversation] { state.conversations.filter { search.isEmpty || $0.title.localizedCaseInsensitiveContains(search) || $0.messages.contains{$0.content.localizedCaseInsensitiveContains(search)} }.sorted{$0.updatedAt>$1.updatedAt} }
    init(preview: Bool = false,chatPreview: Bool = false) {
        self.preview=preview
        let override=ProcessInfo.processInfo.environment["PARTICLEONE_DATA_PATH"]
        library=ModelLibraryStore(root:override.map{URL(fileURLWithPath:$0,isDirectory:true)} ?? WorkspacePersistence.defaultDirectory)
        let last=UserDefaults.standard.string(forKey:"ParticleOne.lastWorkspaceDirectory").map{URL(fileURLWithPath:$0,isDirectory:true)}
        directory=override.map{URL(fileURLWithPath:$0,isDirectory:true)} ?? last.flatMap{FileManager.default.fileExists(atPath:$0.appendingPathComponent("particleone.sqlite").path) ? $0 : nil} ?? WorkspacePersistence.defaultDirectory
        code.host=self
        if !preview {
            do {state=try WorkspacePersistence.load(from:directory);workspaces=try WorkspacePersistence.list(in:directory)}
            catch {saveBlocked=true;notice="Your saved workspace could not be opened. Saving is paused to preserve the original database and transcripts. Open another workspace folder to continue."}
        }
        for index in state.conversations.indices where state.conversations[index].modelID == nil {state.conversations[index].modelID=ModelDescriptor.sarvam.id}
        for index in state.agentSessions.indices where state.agentSessions[index].modelID == nil {state.agentSessions[index].modelID=ModelDescriptor.sarvam.id}
        libraryInstallObserver=installer.objectWillChange.sink { [weak self] _ in
            Task { @MainActor in
                guard let self,let id=self.libraryInstallJob else{return}
                let stage:ModelInstallStage=self.installer.running ? (self.installer.status.hasPrefix("Verifying") ? .verifying : .downloading) : (self.installer.error == nil ? .paused : .failed)
                self.library.updateJob(id,stage:stage,progress:self.installer.progress,detail:self.installer.status)
            }
        }
        if state.conversations.isEmpty { newConversation() }
        else if !state.conversations.contains(where:{$0.id==state.selected}) {state.selected=state.conversations.first?.id}
        if preview && chatPreview {
            var chat=Conversation();chat.title="A small idea, made useful"
            chat.messages=[ChatMessage(role:"user",content:"Write a small Python function that checks if a number is even."),ChatMessage(role:"assistant",content:"Here’s a simple way to do it. The modulo operator gives the remainder after division, so even numbers return zero.\n\n```python\ndef is_even(n):\n    return n % 2 == 0\n\nprint(is_even(12))  # True\n```\n\n## Why this works\n\n- **Readable:** one small function.\n- **Reusable:** works with any integer.\n\n> Even numbers leave no remainder.\n\n[Read about Python](https://docs.python.org/3/)")]
            if CommandLine.arguments.contains("--preview-compact-chat") {chat.messages[1].content="Here’s a simple implementation.\n\n```python\ndef is_even(n):\n    return n % 2 == 0\n```"}
            if CommandLine.arguments.contains("--preview-thinking") {
                chat.messages[1].content="<think>1. **Analyze the input**\n\n- The greeting is **Hi!**.\n- Preserve the user’s exact text.\n\n2. **Choose a response**\n\nKeep the answer brief and friendly.</think>"+chat.messages[1].content
            }
            state.conversations.insert(chat,at:0);state.selected=chat.id
        }
        if preview {if CommandLine.arguments.contains("--preview-thinking-enabled"){state.settings.responseStyle = .brief};status="Design preview";state.username="Curious Maker";state.settings.appearance = CommandLine.arguments.contains("--preview-dark") ? .dark : .light;if CommandLine.arguments.contains("--preview-collapsed"){state.sidebarHidden=true}}
        if preview && CommandLine.arguments.contains("--preview-code"){
            let root=FileManager.default.temporaryDirectory.appendingPathComponent("particle-code-preview-"+UUID().uuidString).appendingPathComponent("Demo Workspace")
            try? FileManager.default.createDirectory(at:root.appendingPathComponent("Sources"),withIntermediateDirectories:true)
            let source="func greeting(name: String) -> String {\n    return \"Hello, \\(name)!\"\n}\n"
            try? source.write(to:root.appendingPathComponent("Sources/Greeting.swift"),atomically:true,encoding:.utf8)
            codeMode=true;code.openProject(root);if !CommandLine.arguments.contains("--preview-code-empty"){code.openFile("Sources/Greeting.swift")}
            if !CommandLine.arguments.contains("--preview-code-empty"){
            code.mutate{session in session.title="A greeting, made personal";session.entries=[AgentEntry("user","Add a greeting function that accepts a name."),AgentEntry("assistant","Added a greeting function with a clear, typed interface.\n\n```swift\nfunc greeting(name: String) -> String {\n    return \"Hello, \\(name)!\"\n}\n```")];session.events=[AgentEvent(AgentCall(name:"read_file",arguments:["path":"Sources/Greeting.swift"]),status:"done",output:source),AgentEvent(AgentCall(name:"write_file",arguments:["path":"Sources/Greeting.swift"]),status:"done",output:"Illustrative design fixture")];session.changes=[AgentChange(path:"Sources/Greeting.swift",before:nil,after:source,beforeHash:nil,afterHash:AgentProject.hash(Data(source.utf8)))]}
            }
        }

    }
    func persist() {
        guard !preview,!saveBlocked else{return}
        do { try WorkspacePersistence.save(state,to:directory);workspaces=try WorkspacePersistence.list(in:directory) } catch { notice="This conversation could not be saved. Check the storage available on your Mac." }
    }
    func inspectModel() {
        guard !preview else { return }
        if settings.modelID == ModelDescriptor.sarvam.id,Self.modelExists(settings.modelPath) {library.rememberExistingSarvam(settings.modelPath,settings:settings);return}
        if let installed=library.installed.first(where:{$0.id == settings.modelID && $0.path == settings.modelPath}),ModelCatalog.allows(installed.descriptor),Self.modelExists(installed.path) {return}
        // Keep every old transcript/model, but never automatically download a
        // model before the user selects Install on first launch.
        showModelLibrary=true
    }

    static func modelExists(_ path: String) -> Bool {
        let root=URL(fileURLWithPath:path)
        if path.hasSuffix(".particle") { return FileManager.default.fileExists(atPath:root.appendingPathComponent("verified-install.json").path) && FileManager.default.fileExists(atPath:root.appendingPathComponent("manifest.json").path) }
        return path.lowercased().hasSuffix(".gguf") && FileManager.default.fileExists(atPath:path)
    }
    func beginInstall(root: URL? = nil, selectWhenComplete: Bool = true) {
        guard ModelCatalog.allows(.sarvam) else {notice=ModelCatalog.outsideCatalog;showSetup=false;showModelLibrary=true;return}
        guard !preview,!modelInstallationActive else { return }
        let destination=root ?? library.managedRoot
        if libraryInstallJob == nil {libraryInstallJob=library.beginDefaultJob(destination:destination)}
        guard libraryInstallJob != nil else {notice=library.message ?? "Another installation is already queued.";return}
        installer.start(root:destination) { [weak self] model in
            guard let self else{return}
            let managed=model.deletingLastPathComponent().standardizedFileURL == self.library.managedRoot.standardizedFileURL
            guard self.library.register(.sarvam,path:model.path,managed:managed) else {
                let detail="The model was verified, but its library record could not be saved. Model files were preserved."
                self.notice=detail
                if let id=self.libraryInstallJob {self.library.updateJob(id,stage:.failed,progress:1,detail:detail);self.libraryInstallJob=nil}
                return
            }
            if self.settings.modelID == ModelDescriptor.sarvam.id {self.library.updateProfile(path:model.path,settings:self.settings)}
            if let id=self.libraryInstallJob {self.library.updateJob(id,stage:.ready,progress:1,detail:"Verified and ready");self.libraryInstallJob=nil}
            if selectWhenComplete {self.state.settings.modelPath=model.path;self.state.settings.modelID=ModelDescriptor.sarvam.id;self.library.updateProfile(path:model.path,settings:self.settings);self.showSetup=false;self.persist();self.loadModel()}
        }
    }
    func chooseModel() {
        showSettings=false;showSetup=false;showModelLibrary=true
        if installer.running {
            installer.pause()
            Task {for _ in 0..<100 {if !installer.running {importLibraryModel();return};try? await Task.sleep(for:.milliseconds(100))}}
        } else {Task {try? await Task.sleep(for:.milliseconds(250));importLibraryModel()}}
    }
    func newConversation() {
        guard !busy,!loading else{return}
        var chat=Conversation();chat.modelID=settings.modelID
        if let empty=state.conversations.first(where:{$0.messages.isEmpty && $0.modelID == settings.modelID}) { chat=empty }
        else { state.conversations.insert(chat,at:0) }
        state.selected=chat.id;draft="";rate=nil;contextUsed=0
        if connected { sendCommand(DesktopCommand("reset",system:currentSystemPrompt,reasoningBudget:settings.responseStyle.budget)) };persist()
    }
    func select(_ id: UUID) {
        guard !busy,!loading,let chat=state.conversations.first(where:{$0.id==id}) else{return}
        let available=prepareConversationModel(chat.modelID)
        state.selected=id;draft="";rate=nil;contextUsed=0
        if available && connected { sendCommand(DesktopCommand("restore",messages:selected?.history ?? [],system:currentSystemPrompt,reasoningBudget:settings.responseStyle.budget)) };persist()
    }
    func requestConversationDeletion(_ id:UUID?=nil){guard !busy,!loading else{return};pendingConversationDeletion=id ?? state.selected}
    func editAndRegenerate(conversationID:UUID,messageID:UUID,text:String)->Bool {
        let replacement=text.trimmingCharacters(in:.whitespacesAndNewlines)
        guard connected,conversationUsesCurrentModel,!busy,!loading,!replacement.isEmpty,replacement.utf8.count<900_000 else{return false}
        guard let original=state.conversations.first(where:{$0.id==conversationID}),var branch=original.continuation(before:messageID) else{notice="That message is no longer available in this workspace.";return false}
        if original.messages.first?.id==messageID {branch.title=String(replacement.prefix(36)).replacingOccurrences(of:"\n",with:" ")+" · edited"}
        let savedDraft=draft
        state.conversations.insert(branch,at:0);state.selected=branch.id;search="";restoreSelected()
        draft=replacement;submit();draft=savedDraft
        return true
    }
    func delete(_ id: UUID) {
        guard !busy,!loading else{return};state.conversations.removeAll{$0.id==id}
        if state.selected==id { state.selected=nil;newConversation() };persist()
    }
    func updateSettings(_ value: OneSettings) {
        let descriptor=library.installed.first(where:{$0.path==value.modelPath})?.descriptor ?? .sarvam
        guard value.isValid(for:descriptor) else{return}
        if busy || loading || library.converting {state.settings.appearance=value.appearance;persist();return}
        let old=state.settings
        state.settings=value;library.updateProfile(path:value.modelPath,settings:value);persist()
        // Appearance and memory preferences never require reading model weights.
        var engineOld=old;engineOld.appearance=value.appearance;engineOld.rememberPersonalDetails=value.rememberPersonalDetails;engineOld.system=value.system;engineOld.responseStyle=value.responseStyle;engineOld.codeResponseStyle=value.codeResponseStyle
        if engineOld != value && connected {reloadWorker()}
        else if (old.system != value.system || old.responseStyle != value.responseStyle) && connected {restoreSelected()}
    }
    func renameWorkspace(_ name:String){let clean=name.trimmingCharacters(in:.whitespacesAndNewlines);guard !clean.isEmpty,clean.count<=80 else{return};state.name=clean;persist()}
    func toggleSidebar(){setSidebarExpanded(state.sidebarHidden)}
    func setSidebarExpanded(_ expanded:Bool){guard state.sidebarHidden==expanded else{return};state.sidebarHidden = !expanded;persist()}
    var modelProcessID:Int32? {worker?.isRunning==true ? worker?.processIdentifier : nil}
    var supportsThinkingControl:Bool {selectedModelDescriptor.supportsReasoning ?? true}
    var thinkingEnabled:Bool {supportsThinkingControl && (codeMode ? settings.codeResponseStyle : settings.responseStyle) != .direct}
    func setThinkingEnabled(_ enabled:Bool){
        guard !busy,!loading,supportsThinkingControl,enabled != thinkingEnabled else{return}
        var value=settings;if codeMode{value.codeResponseStyle=enabled ? .brief : .direct}else{value.responseStyle=enabled ? .brief : .direct};updateSettings(value)
    }
    func setUsername(_ name:String){let clean=name.trimmingCharacters(in:.whitespacesAndNewlines);guard !clean.isEmpty,clean.count<=80 else{return};state.username=clean;persist()}
    func setCodeMode(_ enabled:Bool){guard !busy,!loading else{return};if enabled && !selectedModelDescriptor.supportsTools{notice="This model is available for chat. Its coding tools have not qualified yet.";return};code.flushDraft();codeMode=enabled;if enabled{code.restoreSelection()}else if prepareConversationModel(selected?.modelID){restoreSelected()}}
    func restoreSelected(){contextUsed=0;rate=nil;if !codeMode && conversationUsesCurrentModel && connected{sendCommand(DesktopCommand("restore",messages:selected?.history ?? [],system:currentSystemPrompt,reasoningBudget:settings.responseStyle.budget))}}
    func removeMessage(_ id: UUID){guard !busy,!loading else{return};state.deleteMessage(id);restoreSelected();persist()}
    func saveMemory(_ text:String,source:UUID?=nil){
        let clean=text.trimmingCharacters(in:.whitespacesAndNewlines)
        guard !clean.isEmpty,clean.count<=2000,!busy,!loading else{return}
        guard !state.memories.contains(where:{$0.text.caseInsensitiveCompare(clean) == .orderedSame}) else{return}
        guard state.memories.count<100 else{notice="Memory is full. Remove an older note in Settings before saving another.";return}
        state.memories.append(SavedMemory(text:clean,sourceMessage:source));persist();restoreSelected()
    }
    func removeMemory(_ id:UUID){guard !busy,!loading else{return};state.memories.removeAll{$0.id==id};persist();restoreSelected()}
    func editMemory(_ id:UUID,text:String){guard !busy,!loading,let i=state.memories.firstIndex(where:{$0.id==id}),!text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty,text.count<=2000 else{return};state.memories[i].text=text.trimmingCharacters(in:.whitespacesAndNewlines);persist();restoreSelected()}
    func createWorkspace(_ name:String){
        guard !busy,!loading else{return};let clean=name.trimmingCharacters(in:.whitespacesAndNewlines);guard !clean.isEmpty,clean.count<=80 else{return}
        code.flushDraft();code.workspaceChanged();persist();var fresh=SavedWorkspace();fresh.name=clean;fresh.username=state.username;fresh.settings=state.settings;state=fresh;draft="";search="";newConversation();restoreSelected();persist()
    }
    func openWorkspace(_ id:UUID){
        guard !busy,!loading,id != state.id else{return};persist()
        do {let next=try WorkspacePersistence.open(id,in:directory);activate(next)} catch{notice="This workspace could not be opened. Its saved data has been preserved."}
    }
    private func rememberWorkspaceFolder(){if !preview,ProcessInfo.processInfo.environment["PARTICLEONE_DATA_PATH"]==nil {UserDefaults.standard.set(directory.path,forKey:"ParticleOne.lastWorkspaceDirectory")}}
    private func activate(_ saved:SavedWorkspace){
        var next=saved
        for index in next.conversations.indices where next.conversations[index].modelID == nil {next.conversations[index].modelID=ModelDescriptor.sarvam.id}
        for index in next.agentSessions.indices where next.agentSessions[index].modelID == nil {next.agentSessions[index].modelID=ModelDescriptor.sarvam.id}
        code.flushDraft();code.workspaceChanged()
        var previous=state.settings;previous.responseStyle=next.settings.responseStyle;state=next;draft="";search="";inputVerified=nil
        if state.conversations.isEmpty{newConversation()}
        if previous.arguments(systemOverride:"") != next.settings.arguments(systemOverride:"") && connected {reloadWorker()} else{restoreSelected()}
        persist()
    }
    func openWorkspaceFolder(){
        guard !busy,!loading else{return}
        let panel=NSOpenPanel();panel.canChooseDirectories=true;panel.canChooseFiles=true;panel.message="Open a folder containing a Particle database, or select particleone.sqlite."
        if panel.runModal() == .OK,let url=panel.url {
            let folder=url.pathExtension=="sqlite" ? url.deletingLastPathComponent() : url
            guard FileManager.default.fileExists(atPath:folder.appendingPathComponent("particleone.sqlite").path) || FileManager.default.fileExists(atPath:folder.appendingPathComponent("workspace.json").path) else{notice="That folder has no Particle workspace. Use New workspace to make one.";return}
            do {let next=try WorkspacePersistence.load(from:folder);persist();directory=folder;rememberWorkspaceFolder();saveBlocked=false;activate(next)}catch{notice="That workspace could not be opened. Its saved data has been preserved."}
        }
    }
    func createWorkspaceFolder(){
        guard !busy,!loading else{return};let panel=NSSavePanel();panel.title="Create workspace folder";panel.nameFieldStringValue="Particle Workspace";panel.canCreateDirectories=true
        if panel.runModal() == .OK,let folder=panel.url {
            guard !FileManager.default.fileExists(atPath:folder.path) else{notice="Choose a new folder name to preserve existing files.";return}
            do {var next=SavedWorkspace();next.name=String(folder.lastPathComponent.prefix(80));next.username=state.username;next.settings=state.settings;try WorkspacePersistence.save(next,to:folder);persist();directory=folder;rememberWorkspaceFolder();saveBlocked=false;activate(next)}catch{notice="The workspace folder could not be created."}
        }
    }
    private func reloadWorker(){
        guard worker != nil else{return};unload();expertReloadTask?.cancel()
        expertReloadTask=Task {
            for _ in 0..<150 {guard !Task.isCancelled else{return};if worker==nil{notice=nil;loadModel();return};try? await Task.sleep(for:.milliseconds(100))}
            notice="The model is still stopping. Load it again when it has finished."
        }
    }
    func setExpertCount(_ count: Int) {
        guard !busy,!loading,selectedModelDescriptor.expertRange.contains(count),count != settings.activeExperts else{return}
        var updated=settings;updated.activeExperts=count;updateSettings(updated)
    }
    func loadModel() {
        guard conversationUsesCurrentModel else {notice="This conversation’s model is unavailable. Its transcript remains readable; reinstall its model in Models to continue.";showModelLibrary=true;return}
        guard !loading,!connected,worker==nil,!preview,!library.converting else{return}
        guard ModelCatalog.allows(selectedModelDescriptor) else {notice=ModelCatalog.outsideCatalog;showModelLibrary=true;return}
        guard settings.isValid(for:selectedModelDescriptor) else{notice="These model settings exceed this model’s supported memory or context profile. Choose a smaller capacity in Settings; your saved messages are retained.";return}
        guard settings.modelID == ModelDescriptor.sarvam.id || library.installed.contains(where:{$0.path==settings.modelPath}) else{notice="The selected model’s library record is unavailable. Re-import it to restore its runtime information. Existing chats and files are preserved.";return}
        guard Self.modelExists(settings.modelPath) else {if settings.modelID == ModelDescriptor.sarvam.id{showSetup=true}else{showModelLibrary=true;notice="The selected model’s files are unavailable. Reinstall or re-import it to continue."};return }
        let override=ProcessInfo.processInfo.environment["PARTICLEONE_ENGINE_PATH"]
        let workerName=ArchitectureRegistry.adapter(for:selectedModelDescriptor.architecture).worker
        let bundled=Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/"+workerName)
        let sibling=Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent(workerName)
        let engine=override.map{URL(fileURLWithPath:$0)} ?? (FileManager.default.isExecutableFile(atPath:bundled.path) ? bundled : sibling ?? bundled)
        guard FileManager.default.isExecutableFile(atPath:engine.path) else { notice="The model engine is missing. Rebuild or reinstall Particle.";return }
        unloading=false;rate=nil;contextUsed=0;workerCapabilities=nil;inklingDraftStatus=nil
        let process=Process(),stdin=Pipe(),stdout=Pipe(),stderr=Pipe();let session=UUID();workerSession=session
        let companion = InklingDraftCheckpoint.supports(selectedModelDescriptor) ? InklingDraftCheckpoint.location(in: library.managedRoot) : nil
        var arguments = settings.arguments(for:selectedModelDescriptor,systemOverride:currentSystemPrompt)
        if let companion { arguments += ["--inkling-draft", companion.path] }
        process.executableURL=engine;process.arguments=arguments;process.standardInput=stdin;process.standardOutput=stdout;process.standardError=stderr
        outputReader=DesktopPipeReader { [weak self] data in Task { @MainActor in guard self?.workerSession==session else{return};self?.receive(data) } }
        errorReader=DesktopPipeReader { [weak self] data in Task { @MainActor in guard let self,self.workerSession==session else{return};self.diagnostics.append(String(decoding:data,as:UTF8.self));self.diagnostics=Array(self.diagnostics.suffix(150)) } }
        let reader=outputReader!,logger=errorReader!
        stdout.fileHandleForReading.readabilityHandler={handle in let data=handle.availableData;if data.isEmpty{handle.readabilityHandler=nil}else{reader.accept(data)}}
        stderr.fileHandleForReading.readabilityHandler={handle in let data=handle.availableData;if data.isEmpty{handle.readabilityHandler=nil}else{logger.accept(data)}}
        process.terminationHandler={ [weak self] process in let code=process.terminationStatus;Task { @MainActor in
            guard let self,self.workerSession==session else{return};self.workerSession=UUID();self.unloading=false;self.worker=nil;self.input=nil;self.connected=false;self.loading=false;self.busy=false;self.status="Model offline"
            if code != 0 { self.notice="The model stopped. Another Particle session may already be open, or the model disk may be unavailable. Details are in Settings." }
            self.persist()
        } }
        do {
            loading=true;status="Waking up \(selectedModelName)…";notice=nil;try process.run();worker=process;input=stdin.fileHandleForWriting
            if let companion { prepareInklingDraft(companion) }
        }
        catch { loading=false;status="Model offline";notice="The model engine could not start: \(error.localizedDescription)" }
    }
    private func prepareInklingDraft(_ companion: URL) {
        if (try? InklingDraftCheckpoint.validateSize(companion)) != nil {
            inklingDraftStatus = "DFlash2 companion ready"
            return
        }
        inklingDraftStatus = "Downloading the DFlash2 companion (about 1 GB)"
        guard inklingDraftDownload == nil else { return }
        inklingDraftDownload = Task { [weak self] in
            defer { self?.inklingDraftDownload = nil }
            do {
                try await InklingDraftCheckpoint.install(at: companion)
                guard let self, InklingDraftCheckpoint.supports(self.selectedModelDescriptor) else { return }
                self.inklingDraftStatus = "DFlash2 companion ready"
            } catch is CancellationError {
                return
            } catch {
                guard let self, InklingDraftCheckpoint.supports(self.selectedModelDescriptor) else { return }
                self.inklingDraftStatus = "DFlash2 companion unavailable. " + error.localizedDescription
            }
        }
    }
    func sendCommand(_ command: DesktopCommand) {
        do { guard let input else {return};try input.write(contentsOf:command.line()) }
        catch { notice="The model connection closed. Reload it to continue.";busy=false }
    }
    func submit() {
        let text=draft.trimmingCharacters(in:.whitespacesAndNewlines)
        guard connected,conversationUsesCurrentModel,!busy,!loading,!updateRestartPending,!text.isEmpty,let index=state.conversations.firstIndex(where:{$0.id==state.selected}) else{return}
        guard text.utf8.count<900_000 else {notice="This message is too large. Try a smaller excerpt.";return}
        if settings.rememberPersonalDetails {
            for fact in PersonalMemory.statements(in:text) {saveMemory(fact)}
        }
        inputVerified=nil;expectedInputFingerprint=DesktopTextIdentity.fingerprint(text)
        state.conversations[index].messages.append(ChatMessage(role:"user",content:text))
        let reply=ChatMessage(role:"assistant",content:"",complete:false);currentReply=reply.id
        state.conversations[index].messages.append(reply)
        if state.conversations[index].title=="New conversation" {state.conversations[index].title=String(text.prefix(46)).replacingOccurrences(of:"\n",with:" ")}
        state.conversations[index].updatedAt=Date();draft="";busy=true;status="Reading your message…";prefillProgress=0;notice=nil;persist();sendCommand(DesktopCommand("message",text:text))
    }
    func stop() { if code.active{code.stop();return};interruptModel() }
    func interruptModel() { guard let worker,worker.isRunning else{return};status="Stopping safely…";worker.interrupt() }
    func unload() {
        guard let process=worker else{return};unloading=true;sendCommand(DesktopCommand("quit"));if busy || loading {process.interrupt()};connected=false;loading=true;status="Unloading model…"
    }
    func shutdown() { code.cancelForShutdown();expertReloadTask?.cancel();inklingDraftDownload?.cancel();installer.pause();pauseNativeLibraryInstall();connected=false;loading=true;status="Closing safely…";if busy && !code.active {editReply{$0.finish="cancelled"}};persist();if let process=worker {sendCommand(DesktopCommand("quit"));process.interrupt()} }
    func shutdownWorker() -> Process? {let process=worker ?? nativeLibraryProcess;shutdown();return process}
    func finishShutdown() async {
        await inklingDraftDownload?.value
        let processes=[worker,nativeLibraryProcess].compactMap{$0}
        // The optimizer first stops its own inference child; allow that cleanup
        // to finish before terminating its parent or relaunching an update.
        for _ in 0..<200 {if processes.allSatisfy({!$0.isRunning}) {return};try? await Task.sleep(for:.milliseconds(100))}
        for process in processes where process.isRunning {process.terminate()}
        for _ in 0..<50 {if processes.allSatisfy({!$0.isRunning}) {return};try? await Task.sleep(for:.milliseconds(100))}
    }
    private func editReply(_ change: (inout ChatMessage)->Void) {
        guard let conversation=state.conversations.firstIndex(where:{$0.id==state.selected}),let message=state.conversations[conversation].messages.firstIndex(where:{$0.id==currentReply}) else{return}
        change(&state.conversations[conversation].messages[message])
    }
    private func receive(_ data: Data) {
        guard let event=try? JSONSerialization.jsonObject(with:data) as? [String:Any],let type=event["event"] as? String else{return}
        if code.handle(event){return}
        switch type {
        case "capabilities":
            guard let capabilities = try? JSONDecoder().decode(DesktopCapabilities.self,from:data),capabilities.valid,
                  capabilities.architecture == selectedModelDescriptor.architecture.rawValue,
                  capabilities.nativeExperts == selectedModelDescriptor.activeExperts,
                  capabilities.contextLimit >= settings.context,
                  !selectedModelDescriptor.supportsTools || capabilities.tools else {
                notice="The model worker’s capabilities do not match this installation. Reinstall Particle or re-import the model.";unload();return
            }
            workerCapabilities = capabilities
        case "ready":
            guard !unloading else{return}
            guard selectedModelDescriptor.architecture == .sarvam || workerCapabilities != nil else {notice="This model worker did not provide its required capabilities.";unload();return}
            let first = !connected;connected=true;loading=false;if !busy {status="Ready when you are"}
            if first {
                if !codeMode && conversationUsesCurrentModel {sendCommand(DesktopCommand("restore",messages:selected?.history ?? [],system:currentSystemPrompt,reasoningBudget:settings.responseStyle.budget))}
                else {sendCommand(DesktopCommand("reset",system:currentSystemPrompt,reasoningBudget:settings.responseStyle.budget))}
                code.modelReady()
            }
        case "input":
            inputVerified=(event["utf8_sha256"] as? String)==expectedInputFingerprint
            if inputVerified==false {notice="The submitted text did not match the worker acknowledgment. Reload the model before continuing."}
        case "prefill":
            let done=event["completed"] as? Double ?? 0,total=event["total"] as? Double ?? 1
            prefillProgress=done/max(total,1);status="Reading your message · \(Int(done))/\(Int(total))"
        case "text":status="Writing a response…";if let text=event["text"] as? String {editReply{$0.content+=text}}
        case "turn":
            busy=false;status="Ready when you are"
            let seconds=event["decode_seconds"] as? Double ?? 0
            let decoded=event["decode_tokens"] as? Int
            if let draftStatus = event["draft_status"] as? String, !draftStatus.isEmpty {
                let proposed = event["draft_proposed"] as? Int ?? 0
                let accepted = event["draft_accepted"] as? Int ?? 0
                let count = proposed > 0 ? "DFlash2 accepted \(accepted) of \(proposed) proposals" : "DFlash2 companion ready"
                if draftStatus == "ready" { inklingDraftStatus = count }
                else if draftStatus != "the companion download is pending" {
                    inklingDraftStatus = proposed > 0 ? count + ". Serial decode resumed because " + draftStatus + "." : "Serial decode because " + draftStatus + "."
                }
            }
            contextUsed=event["context_used"] as? Int ?? 0
            let metrics:ResponseMetrics?
            if let tokens=event["tokens"] as? Int,let forwards=event["decode_steps"] as? Int {
                metrics=ResponseMetrics(outputTokens:tokens,decodeSteps:forwards,decodeSeconds:seconds,contextTokens:event["context_used"] as? Int,contextLimit:settings.context,decodeTokens:decoded)
            }else{metrics=nil}
            rate=metrics?.tokensPerSecond
            editReply {if let text=event["text"] as? String{$0.content=text};$0.complete = !["reasoning_limit","unicode_boundary","cancelled","error"].contains(event["finish"] as? String ?? "");$0.finish=event["finish"] as? String;$0.metrics=metrics};persist()
        case "cancelled":contextUsed=0;editReply{$0.finish="cancelled"};busy=false;status="Stopped";persist()
        case "error":editReply{$0.finish="error"};notice=event["message"] as? String ?? "The model needs attention.";busy=false;persist()
        default:break
        }
    }
    func exportConversation() {
        guard let chat=selected,!chat.messages.isEmpty else{return};let panel=NSSavePanel();panel.nameFieldStringValue="\(chat.title).md"
        if panel.runModal() == .OK,let url=panel.url {
            let modelID=chat.modelID ?? ModelDescriptor.sarvam.id
            let assistant=modelID == ModelDescriptor.sarvam.id ? "Churo Chat" : (library.installed.first(where:{$0.id == modelID})?.descriptor.name ?? "Assistant")
            let text="# \(chat.title)\n\n"+chat.messages.filter{$0.finish != "deleted"}.map{"## \($0.role == "user" ? "You" : assistant)\n\n\($0.content)"}.joined(separator:"\n\n")
            do {try text.write(to:url,atomically:true,encoding:.utf8)} catch {notice="The conversation could not be exported."}
        }
    }
}
