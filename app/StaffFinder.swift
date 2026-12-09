// Staff Finder: a Mac front end for find_staff.py.
// Build with app/build.sh. The app runs the project's own .venv Python, so the project folder must stay in place.
import AVFoundation
import AVKit
import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Locations

enum Loc {
    static let project = URL(fileURLWithPath: (Bundle.main.object(forInfoDictionaryKey: "StaffFinderProject") as? String)
        ?? NSHomeDirectory() + "/footfallcam-staff")
    static let python = project.appendingPathComponent(".venv/bin/python")
    static let runs: URL = {
        let u = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Staff Finder/Runs", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }()
}

// MARK: - Model

struct Summary: Decodable {
    struct Used: Decodable { let conf, hit, likely, min_ratio: Double; let min_hits, link_gap, fill_gap: Int; let stride: Int? }
    struct Doubt: Decodable, Hashable { let start, end: Int; let why: String }
    let video: String, frames: Int, fps: Double, present_frames: Int, ranges: [[Int]], sources: [String: Int]
    let tag_frames: [Int]?
    let doubts: [Doubt]?
    let settings: Used?  // nil for runs made before settings existed: those used the defaults
}

/// The knobs of find_staff.py. Defaults match the script.
struct Settings: Codable, Equatable {
    var conf = 0.15, hit = 0.98, likely = 0.9, minRatio = 0.1
    var minHits = 2
    var link = true, linkGap = 15
    var fill = true, fillGap = 50
    var fast = false  // detect people on about every 2nd frame

    init() {}
    init(_ u: Summary.Used?) {
        guard let u else { return }
        conf = u.conf; hit = u.hit; likely = u.likely; minRatio = u.min_ratio; minHits = u.min_hits
        link = u.link_gap >= 0; if link { linkGap = u.link_gap }
        fill = u.fill_gap > 1; if fill { fillGap = u.fill_gap }
        fast = (u.stride ?? 1) != 1
    }

    var args: [String] {
        ["--conf", "\(conf)", "--hit", "\(hit)", "--likely", "\(likely)", "--min-hits", "\(minHits)",
         "--min-ratio", "\(minRatio)", "--link-gap", link ? "\(linkGap)" : "-1", "--fill-gap", fill ? "\(fillGap)" : "0",
         "--stride", fast ? "0" : "1"]
    }

    /// The detector settings: changing them needs a full run.
    func sameDetector(_ o: Settings) -> Bool { abs(conf - o.conf) < 1e-9 && fast == o.fast }

    /// Settings for new videos: the last ones you used.
    static var saved: Settings {
        get { UserDefaults.standard.data(forKey: "settings").flatMap { try? JSONDecoder().decode(Settings.self, from: $0) } ?? Settings() }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: "settings") }
    }
}

struct Run: Identifiable, Hashable {
    static let stamp = "yyyy-MM-dd HH.mm.ss"
    let dir: URL, date: Date, video: URL, summary: Summary?
    var id: URL { dir }
    var name: String { video.lastPathComponent }

    init?(dir: URL) {
        let f = DateFormatter()
        f.dateFormat = Run.stamp
        guard let d = f.date(from: dir.lastPathComponent) else { return nil }
        self.dir = dir
        date = d
        let path = (try? String(contentsOf: dir.appendingPathComponent("video.txt"), encoding: .utf8)) ?? "Unknown video"
        video = URL(fileURLWithPath: path.trimmingCharacters(in: .whitespacesAndNewlines))
        summary = (try? Data(contentsOf: dir.appendingPathComponent("summary.json")))
            .flatMap { try? JSONDecoder().decode(Summary.self, from: $0) }
    }

    static func == (a: Run, b: Run) -> Bool { a.dir == b.dir && (a.summary == nil) == (b.summary == nil) }
    func hash(into h: inout Hasher) { h.combine(dir) }
}

enum Page: Hashable { case new, run(URL) }

struct Job {
    let dir: URL, video: URL
    var redo = false  // true: re-deciding an existing run with new settings (a few seconds)
    var frame = 0, total = 0
    var stage = "Loading the models"
    var firstFrameAt: Date?
}

@MainActor final class Store: ObservableObject {
    @Published var runs: [Run] = []
    @Published var page: Page? = .new { didSet { if oldValue != page { syncDraft() } } }
    @Published var job: Job?
    @Published var alert: String?
    @Published var showSettings = false
    @Published var draft = Settings.saved { didSet { if !syncing { draftChanged() } } }
    @Published var version = 0  // bumps when a run finishes, so the result view reloads its video
    var resumeAt = 0.0  // playback time to keep across a settings update
    private var process: Process?
    private var cancelled = false
    private var syncing = false
    private var pending: (dir: URL, settings: Settings)?
    private var debounce: DispatchWorkItem?

    init() {
        reload()
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                // Do not leave an orphan Python process or a half-written run behind.
                self?.process?.terminate()
                if let dir = self?.job?.dir { try? FileManager.default.removeItem(at: dir) }
            }
        }
    }

    func reload() {
        let dirs = (try? FileManager.default.contentsOfDirectory(at: Loc.runs, includingPropertiesForKeys: nil)) ?? []
        runs = dirs.compactMap(Run.init).sorted { $0.date > $1.date }
    }

    func pick() {
        let p = NSOpenPanel()
        p.allowedContentTypes = [.movie]
        p.message = "Choose an overhead video to analyse"
        if p.runModal() == .OK, let u = p.url { start(u) }
    }

    func start(_ video: URL) {
        guard job == nil else { alert = "A video is already being analysed. Wait for it to finish, or cancel it."; return }
        guard (try? video.resourceValues(forKeys: [.contentTypeKey]).contentType)??.conforms(to: .movie) == true else {
            alert = "\(video.lastPathComponent) is not a video file, or it is missing."; return
        }
        let f = DateFormatter()
        f.dateFormat = Run.stamp
        let dir = Loc.runs.appendingPathComponent(f.string(from: Date()), isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try video.path.write(to: dir.appendingPathComponent("video.txt"), atomically: true, encoding: .utf8)
        } catch { alert = error.localizedDescription; return }
        guard launch(video: video, dir: dir, args: Settings.saved.args, redo: false) else {
            try? FileManager.default.removeItem(at: dir); return
        }
        reload()
        page = .run(dir)
    }

    /// Re-decide an existing run with new settings. Reuses its tracks.csv, so it takes seconds.
    func redo(_ run: Run, _ s: Settings) {
        if job != nil { pending = (run.dir, s); return }
        guard FileManager.default.fileExists(atPath: run.video.path) else {
            alert = "Cannot find the video at \(run.video.path). It was moved or renamed, so its results cannot be updated."; return
        }
        _ = launch(video: run.video, dir: run.dir, args: ["--redo"] + s.args, redo: true)
    }

    private func launch(video: URL, dir: URL, args: [String], redo: Bool) -> Bool {
        guard FileManager.default.isExecutableFile(atPath: Loc.python.path) else {
            alert = "Cannot find the Python setup at \(Loc.python.path). Keep the project folder at \(Loc.project.path)."
            return false
        }
        let logURL = dir.appendingPathComponent("log.txt")
        if !FileManager.default.fileExists(atPath: logURL.path) { FileManager.default.createFile(atPath: logURL.path, contents: nil) }
        let log = try? FileHandle(forWritingTo: logURL)
        _ = try? log?.seekToEnd()

        let p = Process()
        p.executableURL = Loc.python
        p.arguments = ["-u", "find_staff.py", video.path, "--out", dir.path] + args
        p.currentDirectoryURL = Loc.project  // find_staff.py loads yolo11m.pt from here
        p.environment = ProcessInfo.processInfo.environment.merging(["PYTHONUNBUFFERED": "1"]) { $1 }
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        var buffer = ""
        pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            guard !data.isEmpty else { h.readabilityHandler = nil; try? log?.close(); return }
            log?.write(data)
            buffer += String(decoding: data, as: UTF8.self)
            var lines = buffer.components(separatedBy: .newlines)
            buffer = lines.removeLast()
            DispatchQueue.main.async { MainActor.assumeIsolated { lines.forEach { self?.handle($0) } } }
        }
        p.terminationHandler = { [weak self] p in
            let status = p.terminationStatus
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.finished(status, dir: dir, redo: redo) } }
        }
        do { try p.run() } catch {
            alert = "Could not start the analysis: \(error.localizedDescription)"
            return false
        }
        process = p
        cancelled = false
        job = Job(dir: dir, video: video, redo: redo)
        return true
    }

    private func handle(_ line: String) {
        guard var j = job else { return }
        if line.hasPrefix("frame ") {
            let n = line.dropFirst(6).split(separator: "/").compactMap { Int($0) }
            guard n.count == 2 else { return }
            j.frame = n[0]
            j.total = n[1]
            j.stage = "Finding people and name tags"
            if j.firstFrameAt == nil { j.firstFrameAt = Date() }
        } else if line.hasPrefix("writing outputs") {
            j.frame = j.total
            j.stage = "Drawing the results video"
        } else { return }
        job = j
    }

    private func finished(_ status: Int32, dir: URL, redo: Bool) {
        process = nil
        job = nil
        version += 1
        if redo {
            if status != 0 { alert = "Could not apply the new settings. The details are in log.txt in the run's folder." }
        } else if cancelled {
            try? FileManager.default.removeItem(at: dir)
            if page == .run(dir) { page = .new }
        } else {
            NSApp.requestUserAttention(status == 0 ? .informationalRequest : .criticalRequest)
        }
        reload()
        if let p = pending, let r = runs.first(where: { $0.dir == p.dir }) {
            pending = nil
            self.redo(r, p.settings)
        }
    }

    var openRun: Run? {
        guard case .run(let dir)? = page else { return nil }
        return runs.first { $0.dir == dir && $0.summary != nil }
    }

    /// Show the open run's own settings in the panel (or the saved ones on the New page).
    private func syncDraft() {
        syncing = true
        defer { syncing = false }
        draft = openRun.map { Settings($0.summary?.settings) } ?? Settings.saved
    }

    /// A slider moved: remember it for new videos, and update the open run once the slider rests.
    private func draftChanged() {
        Settings.saved = draft
        debounce?.cancel()
        guard let run = openRun else { return }
        var want = draft
        let used = Settings(run.summary?.settings)
        want.conf = used.conf  // the detector settings need a full run
        want.fast = used.fast
        guard want != Settings(run.summary?.settings) else { return }
        let w = DispatchWorkItem { [weak self] in self?.redo(run, want) }
        debounce = w
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: w)
    }

    func cancel() {
        cancelled = true
        process?.terminate()
    }

    func cancelFull() { if job?.redo == false { cancel() } }

    func trash(_ r: Run) {
        try? FileManager.default.trashItem(at: r.dir, resultingItemURL: nil)
        if page == .run(r.dir) { page = .new }
        reload()
    }
}

// MARK: - Helpers

func clock(_ s: Double) -> String {
    String(format: "%d:%04.1f", Int(s) / 60, s.truncatingRemainder(dividingBy: 60))
}

/// Per frame: 0 = no staff, 1 = tag seen on track, 2 = linked track, 3 = gap filled.
func loadFrames(_ dir: URL) -> [UInt8] {
    guard let text = try? String(contentsOf: dir.appendingPathComponent("staff.csv"), encoding: .utf8) else { return [] }
    return text.split(whereSeparator: \.isNewline).dropFirst().map { line in
        let c = line.split(separator: ",", omittingEmptySubsequences: false)
        guard c.count >= 10, c[2] == "1" else { return 0 }
        return c[9] == "tag" ? 1 : c[9] == "link" ? 2 : 3
    }
}

func thumbnail(_ url: URL) async -> NSImage? {
    let g = AVAssetImageGenerator(asset: AVURLAsset(url: url))
    g.appliesPreferredTrackTransform = true
    g.maximumSize = CGSize(width: 1000, height: 1000)
    guard let (cg, _) = try? await g.image(at: CMTime(seconds: 1, preferredTimescale: 600)) else { return nil }
    return NSImage(cgImage: cg, size: .zero)
}

/// Stands in for @State: the Command Line Tools ship without the SwiftUI macro plugin that @State now needs.
final class Box<T>: ObservableObject {
    @Published var value: T
    init(_ v: T) { value = v }
}

let staffGreen = Color(red: 0.20, green: 0.74, blue: 0.45)
let linkBlue = Color(red: 0.30, green: 0.55, blue: 0.96)
let gapOrange = Color(red: 0.95, green: 0.66, blue: 0.23)
let tagRed = Color(red: 0.82, green: 0.14, blue: 0.18)
let doubtYellow = Color(red: 0.98, green: 0.78, blue: 0.10)

// MARK: - App

@main struct StaffFinderApp: App {
    @StateObject private var store = Store()

    var body: some Scene {
        Window("Staff Finder", id: "main") {
            ContentView()
                .environmentObject(store)
                .frame(minWidth: 980, minHeight: 700)
                .onOpenURL { store.start($0) }
                .tint(staffGreen)
        }
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Video…") { store.pick() }.keyboardShortcut("o")
            }
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var store: Store

    var body: some View {
        NavigationSplitView {
            Sidebar().navigationSplitViewColumnWidth(min: 220, ideal: 260)
        } detail: {
            Detail()
                .inspector(isPresented: $store.showSettings) {
                    SettingsPanel().inspectorColumnWidth(min: 280, ideal: 310, max: 400)
                }
                .toolbar {
                    ToolbarItem(placement: .primaryAction) {
                        Button { store.showSettings.toggle() } label: { Label("Settings", systemImage: "slider.horizontal.3") }
                            .help("Show or hide the detection settings")
                    }
                }
        }
        .alert("Staff Finder", isPresented: Binding(get: { store.alert != nil }, set: { if !$0 { store.alert = nil } })) {
            Button("OK") {}
        } message: {
            Text(store.alert ?? "")
        }
    }
}

// MARK: - Sidebar

struct Sidebar: View {
    @EnvironmentObject var store: Store

    var body: some View {
        List(selection: $store.page) {
            Label("New Analysis", systemImage: "plus.viewfinder").tag(Page.new)
            Section("Results") {
                if store.runs.isEmpty {
                    Text("Your results show here").foregroundStyle(.tertiary)
                }
                ForEach(store.runs) { r in
                    RunRow(run: r)
                        .tag(Page.run(r.dir))
                        .contextMenu {
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([r.dir]) }
                            Divider()
                            Button("Move to Trash", role: .destructive) { store.trash(r) }
                                .disabled(store.job?.dir == r.dir)
                        }
                }
            }
        }
        .listStyle(.sidebar)
    }
}

struct RunRow: View {
    @EnvironmentObject var store: Store
    let run: Run

    var body: some View {
        HStack(spacing: 10) {
            Group {
                if store.job?.dir == run.dir {
                    ProgressView().controlSize(.small)
                } else if run.summary != nil {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(staffGreen)
                } else {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                }
            }
            .frame(width: 18)
            VStack(alignment: .leading, spacing: 2) {
                Text(run.name).lineLimit(1).truncationMode(.middle)
                Text(subtitle).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .padding(.vertical, 3)
    }

    var subtitle: String {
        let when = run.date.formatted(date: .abbreviated, time: .shortened)
        if let j = store.job, j.dir == run.dir {
            if j.redo { return "Updating…" }
            return j.total > 0 ? "Analysing · \(Int(100 * Double(j.frame) / Double(j.total)))%" : "Starting…"
        }
        guard let s = run.summary else { return "Did not finish · \(when)" }
        return "Staff in \(Int((100 * Double(s.present_frames) / Double(max(s.frames, 1))).rounded()))% · \(when)"
    }
}

// MARK: - Detail pages

struct Detail: View {
    @EnvironmentObject var store: Store

    var body: some View {
        switch store.page {
        case .run(let dir)?:
            if let j = store.job, j.dir == dir, !j.redo {
                RunningView(job: j)
            } else if let r = store.runs.first(where: { $0.dir == dir }) {
                if let s = r.summary { ResultView(run: r, summary: s).id("\(dir.path)#\(store.version)") } else { FailedView(run: r) }
            } else {
                DropView()
            }
        default:
            DropView()
        }
    }
}

struct DropView: View {
    @EnvironmentObject var store: Store
    @StateObject private var targeted = Box(false)

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 24, style: .continuous)
        VStack(spacing: 18) {
            Image(systemName: "person.crop.rectangle.badge.plus")
                .font(.system(size: 60, weight: .light))
                .foregroundStyle(.tint)
                .symbolEffect(.bounce, value: targeted.value)
            Text("Find the staff member").font(.largeTitle.weight(.semibold))
            Text("Drop an overhead video here. Staff Finder looks for the person with the name tag, and marks where they are in every frame.")
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
                .frame(maxWidth: 440)
            if let j = store.job {
                Button { store.page = .run(j.dir) } label: {
                    Label("Analysing \(j.video.lastPathComponent)…", systemImage: "hourglass")
                }
                .controlSize(.large)
                Text("You can start a new video when this one is done.").font(.caption).foregroundStyle(.tertiary)
            } else {
                Button { store.pick() } label: { Text("Choose Video…").frame(minWidth: 150) }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .keyboardShortcut(.defaultAction)
                Text("MP4 or MOV  ·  runs on this Mac  ·  takes about 3× the video length")
                    .font(.caption).foregroundStyle(.tertiary)
            }
        }
        .padding(48)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(shape.fill(targeted.value ? Color.accentColor.opacity(0.08) : .clear))
        .overlay(shape.strokeBorder(targeted.value ? Color.accentColor : Color.secondary.opacity(0.3),
                                    style: StrokeStyle(lineWidth: 2, dash: [9, 7])))
        .padding(28)
        .animation(.easeOut(duration: 0.15), value: targeted.value)
        .onDrop(of: [.fileURL], isTargeted: $targeted.value) { providers in
            guard store.job == nil, let p = providers.first else { return false }
            _ = p.loadObject(ofClass: URL.self) { url, _ in
                if let url { DispatchQueue.main.async { store.start(url) } }
            }
            return true
        }
    }
}

struct RunningView: View {
    @EnvironmentObject var store: Store
    let job: Job
    @StateObject private var thumb = Box<NSImage?>(nil)

    var body: some View {
        VStack(spacing: 24) {
            ZStack {
                RoundedRectangle(cornerRadius: 16, style: .continuous).fill(.quaternary)
                if let img = thumb.value {
                    Image(nsImage: img).resizable().aspectRatio(contentMode: .fill)
                }
            }
            .aspectRatio(4 / 3, contentMode: .fit)
            .frame(maxWidth: 420)
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            .shadow(color: .black.opacity(0.18), radius: 16, y: 8)

            VStack(spacing: 6) {
                Text(job.video.lastPathComponent).font(.title2.weight(.semibold))
                Text(job.stage).foregroundStyle(.secondary)
            }
            VStack(spacing: 8) {
                if job.total > 0 {
                    ProgressView(value: Double(job.frame), total: Double(job.total))
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
                Text(detail).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
            .frame(maxWidth: 420)
            Button("Cancel", role: .cancel) { store.cancelFull() }.controlSize(.large)
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .task(id: job.video) { thumb.value = await thumbnail(job.video) }
    }

    var detail: String {
        guard job.total > 0, let t0 = job.firstFrameAt else { return "Starting up…" }
        if job.frame >= job.total { return "Almost done" }
        let head = "Frame \(job.frame.formatted()) of \(job.total.formatted())"
        guard job.frame >= 30 else { return head }
        let left = Date().timeIntervalSince(t0) / Double(job.frame) * Double(job.total - job.frame) + 15
        return head + (left < 90 ? " · about \(Int(left / 10 + 1) * 10) s left" : " · about \(Int((left / 60).rounded())) min left")
    }
}

struct FailedView: View {
    @EnvironmentObject var store: Store
    let run: Run

    var body: some View {
        let log = (try? String(contentsOf: run.dir.appendingPathComponent("log.txt"), encoding: .utf8)) ?? ""
        let tail = log.split(whereSeparator: \.isNewline).suffix(30).joined(separator: "\n")
        VStack(spacing: 14) {
            Image(systemName: "exclamationmark.triangle").font(.system(size: 44)).foregroundStyle(.orange)
            Text("The analysis did not finish").font(.title2.weight(.semibold))
            Text(run.name).foregroundStyle(.secondary)
            ScrollView {
                Text(tail.isEmpty ? "No output was recorded." : tail)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }
            .frame(maxWidth: 680, maxHeight: 280)
            .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            HStack {
                Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([run.dir]) }
                Button("Try Again") { store.start(run.video) }
                    .buttonStyle(.borderedProminent)
                    .disabled(store.job != nil)
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - Results

@MainActor final class PlayerModel: ObservableObject {
    let player: AVPlayer
    @Published var time: Double = 0
    @Published var aspect: CGFloat = 4 / 3

    init(url: URL) {
        let asset = AVURLAsset(url: url)
        player = AVPlayer(playerItem: AVPlayerItem(asset: asset))
        player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 25), queue: .main) { [weak self] t in
            MainActor.assumeIsolated { self?.time = t.seconds }
        }
        Task { [weak self] in
            if let track = try? await asset.loadTracks(withMediaType: .video).first,
               let size = try? await track.load(.naturalSize), size.height > 0 {
                self?.aspect = size.width / size.height
            }
        }
    }

    func seek(_ s: Double) {
        time = s
        player.seek(to: CMTime(seconds: s, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    }
}

struct ResultView: View {
    @EnvironmentObject var store: Store
    let run: Run, summary: Summary
    @StateObject private var pm: PlayerModel
    @StateObject private var frames = Box<[UInt8]>([])

    init(run: Run, summary: Summary) {
        self.run = run
        self.summary = summary
        _pm = StateObject(wrappedValue: PlayerModel(url: run.dir.appendingPathComponent("annotated.mp4")))
    }

    var fps: Double { summary.fps > 0 ? summary.fps : 25 }
    var updating: Bool { store.job?.dir == run.dir && store.job?.redo == true }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                header
                if summary.present_frames == 0 {
                    HStack {
                        Label("No staff member was found. If you expected one, lower Tag certainty in Settings.", systemImage: "info.circle")
                        Spacer()
                        Button("Open Settings") { store.showSettings = true }
                    }
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
                stats
                PlayerView(player: pm.player)
                    .aspectRatio(pm.aspect, contentMode: .fit)
                    .overlay {
                        if updating {
                            ProgressView("Applying settings…").padding(16)
                                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: 460)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                timeline
                checks
                appearances
            }
            .padding(24)
            .frame(maxWidth: 1000)
            .frame(maxWidth: .infinity)
        }
        .task {
            frames.value = loadFrames(run.dir)
            if store.resumeAt > 0 { pm.seek(store.resumeAt); store.resumeAt = 0 }
        }
        .onChange(of: updating) { _, now in
            // the script rewrites annotated.mp4: let go of it first, and come back to the same moment after
            if now { store.resumeAt = pm.time; pm.player.replaceCurrentItem(with: nil) }
        }
        .onDisappear { pm.player.pause() }
    }

    var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 4) {
                Text(run.name).font(.title.weight(.semibold)).lineLimit(1).truncationMode(.middle)
                Text(run.date.formatted(date: .long, time: .shortened)).foregroundStyle(.secondary)
            }
            Spacer()
            Button { NSWorkspace.shared.activateFileViewerSelecting([run.dir.appendingPathComponent("staff.csv")]) } label: {
                Label("Show in Finder", systemImage: "folder")
            }
            Button(action: saveCSV) { Label("Save CSV…", systemImage: "square.and.arrow.down") }
                .buttonStyle(.borderedProminent)
        }
        .controlSize(.large)
    }

    var stats: some View {
        let pct = 100 * Double(summary.present_frames) / Double(max(summary.frames, 1))
        let first = summary.ranges.first.map { clock(Double($0[0]) / fps) }
        return HStack(spacing: 12) {
            StatCard(symbol: "person.fill.viewfinder", title: "Staff on screen", value: "\(Int(pct.rounded()))%",
                     note: "\(summary.present_frames.formatted()) of \(summary.frames.formatted()) frames")
            StatCard(symbol: "clock", title: "Time on screen", value: String(format: "%.1f s", Double(summary.present_frames) / fps),
                     note: String(format: "of %.1f s", Double(summary.frames) / fps))
            StatCard(symbol: "arrow.left.arrow.right", title: "Appearances", value: "\(summary.ranges.count)",
                     note: first.map { "first seen at \($0)" } ?? "never seen")
        }
    }

    var timeline: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Timeline").font(.headline)
                Spacer()
                Legend(color: tagRed, text: "Tag detected", tick: true)
                Legend(color: staffGreen, text: "Tag seen on track")
                Legend(color: linkBlue, text: "Linked track (tag hidden)")
                Legend(color: gapOrange, text: "Gap filled")
                if !(summary.doubts ?? []).isEmpty { Legend(color: doubtYellow, text: "Check") }
            }
            TimelineBar(frames: frames.value, tags: summary.tag_frames ?? [], doubts: summary.doubts ?? [],
                        position: pm.time * fps) { pm.seek($0 / fps) }
                .frame(height: 52)
            HStack {
                Text("0:00")
                Spacer()
                Text(clock(Double(summary.frames) / fps))
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder var checks: some View {
        if let ds = summary.doubts, !ds.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("Check these moments").font(.headline)
                Text("The answer is less sure here. Watch them before you trust them.")
                    .font(.callout).foregroundStyle(.secondary)
                ForEach(ds, id: \.self) { d in
                    Button {
                        pm.seek(Double(d.start) / fps)
                        pm.player.play()
                    } label: {
                        HStack {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(doubtYellow)
                            Text("\(clock(Double(d.start) / fps)) – \(clock(Double(d.end + 1) / fps))").monospacedDigit()
                            Text(d.why).foregroundStyle(.secondary)
                            Spacer()
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .controlSize(.large)
                }
            }
        }
    }

    @ViewBuilder var appearances: some View {
        if !summary.ranges.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("Appearances").font(.headline)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 190), spacing: 8)], alignment: .leading, spacing: 8) {
                    ForEach(summary.ranges, id: \.self) { r in
                        Button {
                            pm.seek(Double(r[0]) / fps)
                            pm.player.play()
                        } label: {
                            Label("\(clock(Double(r[0]) / fps)) – \(clock(Double(r[1] + 1) / fps))", systemImage: "play.fill")
                                .monospacedDigit()
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .controlSize(.large)
                        .help("Frames \(r[0])–\(r[1])")
                    }
                }
            }
        }
    }

    func saveCSV() {
        let p = NSSavePanel()
        p.allowedContentTypes = [.commaSeparatedText]
        p.nameFieldStringValue = run.video.deletingPathExtension().lastPathComponent + "-staff.csv"
        guard p.runModal() == .OK, let dest = p.url else { return }
        try? FileManager.default.removeItem(at: dest)  // the panel already asked to replace
        try? FileManager.default.copyItem(at: run.dir.appendingPathComponent("staff.csv"), to: dest)
    }
}

/// AppKit's player view. SwiftUI's VideoPlayer crashes when built with the Command Line Tools only.
struct PlayerView: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> AVPlayerView {
        let v = AVPlayerView()
        v.player = player
        v.controlsStyle = .floating
        v.showsFullScreenToggleButton = true
        return v
    }

    func updateNSView(_ v: AVPlayerView, context: Context) { v.player = player }
}

struct StatCard: View {
    let symbol: String, title: String, value: String, note: String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(title, systemImage: symbol).font(.subheadline).foregroundStyle(.secondary)
            Text(value).font(.system(size: 30, weight: .semibold, design: .rounded)).monospacedDigit()
            Text(note).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}

struct Legend: View {
    let color: Color, text: String
    var tick = false

    var body: some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: tick ? 1 : 3).fill(color).frame(width: tick ? 3 : 12, height: 12)
            Text(text).font(.caption).foregroundStyle(.secondary)
        }
        .padding(.leading, 8)
    }
}

/// Tag marks above coloured runs of staff presence, with a draggable playhead. `position` and `seek` are in frames.
struct TimelineBar: View {
    let frames: [UInt8]
    let tags: [Int]
    let doubts: [Summary.Doubt]
    let position: Double
    let seek: (Double) -> Void

    var body: some View {
        GeometryReader { geo in
            Canvas { ctx, full in
                let n = CGFloat(max(frames.count, 1))
                for f in tags {
                    ctx.fill(Path(CGRect(x: full.width * CGFloat(f) / n, y: 0, width: 1.5, height: 8)), with: .color(tagRed))
                }
                for d in doubts {  // thin yellow band under the bar
                    let x0 = full.width * CGFloat(d.start) / n, x1 = full.width * CGFloat(d.end + 1) / n
                    ctx.fill(Path(roundedRect: CGRect(x: x0, y: full.height - 4, width: max(x1 - x0, 3), height: 4), cornerRadius: 2),
                             with: .color(doubtYellow))
                }
                ctx.translateBy(x: 0, y: 12)
                let size = CGSize(width: full.width, height: full.height - 18)
                let track = Path(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: 8)
                ctx.fill(track, with: .color(.secondary.opacity(0.15)))
                ctx.clip(to: track)
                var i = 0
                while i < frames.count {
                    var j = i
                    while j < frames.count && frames[j] == frames[i] { j += 1 }
                    if frames[i] != 0 {
                        let r = CGRect(x: size.width * CGFloat(i) / n, y: 0, width: size.width * CGFloat(j - i) / n, height: size.height)
                        ctx.fill(Path(r), with: .color([.clear, staffGreen, linkBlue, gapOrange][Int(frames[i])]))
                    }
                    i = j
                }
                let x = min(max(size.width * CGFloat(position) / n, 1.5), size.width - 1.5)
                ctx.fill(Path(roundedRect: CGRect(x: x - 1.5, y: 0, width: 3, height: size.height), cornerRadius: 1.5),
                         with: .color(.primary))
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                seek(Double(min(max(v.location.x / geo.size.width, 0), 1)) * Double(frames.count))
            })
        }
    }
}

// MARK: - Settings

extension Binding where Value == Int {
    var asDouble: Binding<Double> { Binding<Double>(get: { Double(wrappedValue) }, set: { wrappedValue = Int($0.rounded()) }) }
}

struct SliderRow: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>, step: Double
    let shown: (Double) -> String
    let help: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                Spacer()
                Text(shown(value)).monospacedDigit().foregroundStyle(.secondary)
            }
            Slider(value: $value, in: range, step: step)
            Text(help).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, 2)
    }
}

struct SettingsPanel: View {
    @EnvironmentObject var store: Store

    var body: some View {
        let run = store.openRun
        let used = run.map { Settings($0.summary?.settings) }
        Form {
            Section {
                Text(run.map { "Changes update \($0.name) right away. New videos use the same settings." }
                     ?? "New videos use these settings.")
                    .font(.callout).foregroundStyle(.secondary)
                if store.job?.redo == true {
                    HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Applying…").foregroundStyle(.secondary) }
                }
            }
            Section("Name tag") {
                SliderRow(title: "Tag certainty", value: $store.draft.hit, range: 0.90...0.999, step: 0.001,
                          shown: { String(format: "%.3f", $0) },
                          help: "How sure the tag model must be at least once on a track. Lower it if the staff member is missed. Raise it if someone else is marked.")
                SliderRow(title: "Backup score", value: $store.draft.likely, range: 0.5...0.98, step: 0.01,
                          shown: { String(format: "%.2f", $0) },
                          help: "Score that counts as a second sighting of the tag.")
                SliderRow(title: "Backup sightings", value: $store.draft.minHits.asDouble, range: 1...10, step: 1,
                          shown: { "\(Int($0))" },
                          help: "Frames at the backup score a track needs. One lucky frame is not enough.")
                SliderRow(title: "Tag share of track", value: $store.draft.minRatio, range: 0...0.5, step: 0.01,
                          shown: { "\(Int(($0 * 100).rounded()))%" },
                          help: "Share of a track's frames that must look like the tag. Stops a long track of someone else from counting.")
            }
            Section("Tracking") {
                Toggle("Link track pieces", isOn: $store.draft.link)
                if store.draft.link {
                    SliderRow(title: "Longest link gap", value: $store.draft.linkGap.asDouble, range: 1...50, step: 1,
                              shown: { "\(Int($0)) frames" },
                              help: "Join a track that ends near where the staff track starts, such as when they sit with the tag hidden.")
                }
                Toggle("Fill short gaps", isOn: $store.draft.fill)
                if store.draft.fill {
                    SliderRow(title: "Longest gap to fill", value: $store.draft.fillGap.asDouble, range: 2...150, step: 1,
                              shown: { "\(Int($0)) frames" },
                              help: "Draw a straight line across frames where the detector lost the staff member.")
                }
            }
            Section("People detector") {
                SliderRow(title: "Detector confidence", value: $store.draft.conf, range: 0.05...0.5, step: 0.01,
                          shown: { String(format: "%.2f", $0) },
                          help: "Lower finds more people but also more false ones. This needs a full run, about 3× the video length.")
                Toggle("Fast mode", isOn: $store.draft.fast)
                Text("About 2× faster. Finds people on every 2nd frame only, so tracks break more often and the seated start can be lost. Needs a full run.")
                    .font(.caption).foregroundStyle(.secondary)
                if let run, let used, !used.sameDetector(store.draft) {
                    Button("Run \(run.name) again with this") { store.start(run.video) }
                        .disabled(store.job != nil)
                }
            }
            Section {
                Button("Reset to Defaults") { store.draft = Settings() }
                    .disabled(store.draft == Settings())
            }
        }
        .formStyle(.grouped)
    }
}
