// JevEars: macOS speech recognition for voice mode.
//
// Two ways to listen:
//   push to talk (the default): the microphone stays off until voice mode sends SIGUSR1 (the key
//     went down), and goes off again at SIGUSR2 (the key came up).
//   --continuous: the microphone stays on, and the recognizer runs in back-to-back segments, so
//     voice mode can watch for its wake phrase. SIGUSR1 drops the segment being heard and starts a
//     new one; a segment also ends when the recognizer finishes it or after maxSegment seconds.
//
// What it hears is appended to a file, one JSON object per line:
//   {"pid": 123}                              first, so the caller can signal and end it
//   {"ready": true, "on_device": true}        permissions granted, listening (or waiting for the key)
//   {"text": "Open Git", "final": false, "segment": 1}   revised as more is heard
//   {"text": "Open GitHub.", "final": true, "segment": 1} the whole utterance or segment, maybe ""
//   {"notice": "..."}                         something worth showing, and it carries on
//   {"error": "..."}                          and then it exits
//
// It runs as its own app, launched with `open`, so macOS asks for and records its microphone and
// speech recognition permissions, rather than those of the terminal, which cannot declare them.
//
// Arguments: --out FILE (must exist) --parent PID --words FILE (one per line) [--continuous]

import AppKit
import AVFoundation
import Speech

let finishTimeout = 2.0  // seconds to wait, after the key comes up, for the recognizer's last word
let maxSegment = 60.0  // continuous: seconds before a segment is ended and a new one started
let retryDelay = 2.0  // continuous: seconds between tries to reopen a microphone that went away

struct Options {
    var out = ""
    var parent: Int32 = 0
    var words: [String] = []
    var continuous = false
}

func parseOptions() -> Options {
    var options = Options()
    var args = CommandLine.arguments.dropFirst().makeIterator()
    while let arg = args.next() {
        if arg == "--continuous" {
            options.continuous = true
            continue
        }
        let value = args.next() ?? ""
        switch arg {
        case "--out": options.out = value
        case "--parent": options.parent = Int32(value) ?? 0
        case "--words":
            let text = (try? String(contentsOfFile: value, encoding: .utf8)) ?? ""
            options.words = text.split(separator: "\n").map(String.init)
        default: break
        }
    }
    return options
}

let options = parseOptions()
let output: FileHandle = {
    guard let handle = FileHandle(forWritingAtPath: options.out) else { exit(2) }
    handle.seekToEndOfFile()
    return handle
}()

func emit(_ fields: [String: Any]) {
    guard var line = try? JSONSerialization.data(withJSONObject: fields) else { return }
    line.append(0x0A)
    output.write(line)
}

func fail(_ message: String) -> Never {
    emit(["error": message])
    exit(1)
}

final class Ears {
    let recognizer: SFSpeechRecognizer
    let engine = AVAudioEngine()
    let lock = NSLock()
    var request: SFSpeechAudioBufferRecognitionRequest?  // guarded by lock: the audio thread appends to it
    var task: SFSpeechRecognitionTask?
    var utterance = 0  // counts utterances (holds, or segments), so a finished one's late callbacks are ignored
    var open = false  // an utterance is being heard or finished, and has not been reported yet
    var text = ""
    var started = Date()  // when the utterance began
    var reopening = false  // continuous: a reopen is scheduled

    init(recognizer: SFSpeechRecognizer) {
        self.recognizer = recognizer
        installTap()
    }

    /// Whether there is a microphone: a Mac mini has none of its own.
    var hasMicrophone: Bool {
        let format = engine.inputNode.outputFormat(forBus: 0)
        return format.sampleRate > 0 && format.channelCount > 0
    }

    func installTap() {
        let input = engine.inputNode
        input.removeTap(onBus: 0)
        guard hasMicrophone else { return }
        input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { [weak self] buffer, _ in
            guard let self else { return }
            self.lock.lock()
            let request = self.request
            self.lock.unlock()
            request?.append(buffer)
        }
        engine.prepare()
    }

    func startEngine() throws {
        guard hasMicrophone else {
            throw NSError(domain: "JevEars", code: 1, userInfo: [NSLocalizedDescriptionKey: "there is no microphone; plug one in"])
        }
        if !engine.isRunning {
            try engine.start()
        }
    }

    /// Start recognizing a new utterance from the audio that comes next.
    func begin() {
        utterance += 1
        let mine = utterance
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        request.contextualStrings = options.words
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        text = ""
        open = true
        started = Date()
        lock.lock()
        self.request = request
        lock.unlock()
        task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            DispatchQueue.main.async { self?.heard(mine, result, error) }
        }
    }

    /// The key went down: turn the microphone on and start a new utterance.
    func hold() {
        if open {
            finish()  // the last one was still finishing
        }
        begin()
        do {
            try startEngine()
        } catch {
            fail("could not open the microphone: \(error.localizedDescription)")
        }
    }

    /// The key came up: turn the microphone off, and report the utterance once the recognizer is done.
    func release() {
        guard open else { return }
        engine.stop()
        lock.lock()
        request?.endAudio()
        request = nil
        lock.unlock()
        let mine = utterance
        DispatchQueue.main.asyncAfter(deadline: .now() + finishTimeout) { [weak self] in
            if let self, self.utterance == mine, self.open {
                self.finish()
            }
        }
    }

    /// Continuous: open the microphone and keep it open, retrying while there is none.
    func listenContinuously() {
        do {
            try startEngine()
            begin()
        } catch {
            emit(["notice": "could not open the microphone (\(error.localizedDescription)); trying again"])
            DispatchQueue.main.asyncAfter(deadline: .now() + retryDelay) { [weak self] in self?.reopen() }
        }
        Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            guard let self, self.open, Date().timeIntervalSince(self.started) > maxSegment else { return }
            self.next()  // keep segments short: a long one slows the recognizer
        }
        NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            // A microphone was plugged in or taken away: one reopen for a burst of these.
            guard let self, !self.reopening else { return }
            self.reopening = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                self?.reopening = false
                self?.reopen()
            }
        }
    }

    /// Continuous: start over with whatever microphone there is now.
    func reopen() {
        if open {
            drop()
        }
        engine.stop()
        installTap()
        do {
            try startEngine()
            begin()
            emit(["notice": "listening again"])
        } catch {
            DispatchQueue.main.asyncAfter(deadline: .now() + retryDelay) { [weak self] in
                guard let self, !self.engine.isRunning else { return }
                self.reopen()
            }
        }
    }

    /// Continuous, at SIGUSR1: forget the segment being heard and start a new one.
    func reset() {
        guard engine.isRunning else { return }
        drop()
        begin()
    }

    /// Continuous: finish this segment, reporting it, and go straight on to the next.
    func next() {
        finish()
        if engine.isRunning {
            begin()
        }
    }

    func heard(_ mine: Int, _ result: SFSpeechRecognitionResult?, _ error: Error?) {
        guard mine == utterance, open else { return }
        if let result {
            let now = result.bestTranscription.formattedString
            if now != text {
                text = now
                emit(["text": text, "final": false, "segment": mine])
            }
        }
        // "No speech detected" arrives as an error: the utterance is over either way.
        if result?.isFinal == true || error != nil {
            if options.continuous {
                // An error with nothing heard can repeat at once (the recognizer is busy or gone):
                // wait a moment before the next segment, rather than spin.
                let pause = (error != nil && text.isEmpty) ? 1.0 : 0.0
                finish()
                DispatchQueue.main.asyncAfter(deadline: .now() + pause) { [weak self] in
                    guard let self, !self.open, self.engine.isRunning, self.utterance == mine else { return }
                    self.begin()
                }
            } else {
                finish()
            }
        }
    }

    /// End the utterance without reporting it.
    func drop() {
        lock.lock()
        request?.endAudio()
        request = nil
        lock.unlock()
        task?.cancel()
        task = nil
        open = false
    }

    func finish() {
        if engine.isRunning && !options.continuous {
            engine.stop()  // the recognizer gave up while the key was still held
        }
        drop()
        emit(["text": text, "final": true, "segment": utterance])
    }
}

var ears: Ears?
var signalSources: [DispatchSourceSignal] = []

func onSignal(_ number: Int32, _ handler: @escaping () -> Void) {
    signal(number, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
    source.setEventHandler(handler: handler)
    source.resume()
    signalSources.append(source)
}

func listen() {
    guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US")) else {
        fail("macOS has no speech recognizer for en-US")
    }
    let ear = Ears(recognizer: recognizer)
    ears = ear
    if options.continuous {
        onSignal(SIGUSR1) { ear.reset() }
        ear.listenContinuously()
    } else {
        onSignal(SIGUSR1) { ear.hold() }
        onSignal(SIGUSR2) { ear.release() }
    }
    Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in
        if options.parent > 0 && kill(options.parent, 0) != 0 {
            exit(0)  // voice mode is gone
        }
    }
    emit(["ready": true, "on_device": recognizer.supportsOnDeviceRecognition])
}

emit(["pid": Int(getpid())])
SFSpeechRecognizer.requestAuthorization { status in
    DispatchQueue.main.async {
        guard status == .authorized else {
            fail("speech recognition is not allowed: System Settings > Privacy & Security > Speech Recognition > JevEars")
        }
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async {
                guard granted else {
                    fail("the microphone is not allowed: System Settings > Privacy & Security > Microphone > JevEars")
                }
                listen()
            }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
app.run()
