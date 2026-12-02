// footqa Apple Vision probe: one JSON line per image path (args or stdin). Offline, no model download.
import Foundation
import Vision
import CoreImage

func box(_ r: CGRect) -> [Double] { [Double(r.minX), Double(r.minY), Double(r.width), Double(r.height)] }

func analyze(_ path: String, wantPrint: Bool) -> [String: Any] {
    var out: [String: Any] = ["path": path]
    let url = URL(fileURLWithPath: path)
    guard let ci = CIImage(contentsOf: url) else { out["error"] = "unreadable"; return out }
    out["w"] = Int(ci.extent.width); out["h"] = Int(ci.extent.height)
    let handler = VNImageRequestHandler(ciImage: ci, options: [:])
    let humans = VNDetectHumanRectanglesRequest(); humans.upperBodyOnly = false
    let faces = VNDetectFaceRectanglesRequest()
    let text = VNRecognizeTextRequest(); text.recognitionLevel = .accurate
    text.recognitionLanguages = ["ja-JP", "en-US"]; text.usesLanguageCorrection = false
    let cls = VNClassifyImageRequest()
    let fp = VNGenerateImageFeaturePrintRequest()
    let aes = VNCalculateImageAestheticsScoresRequest()
    let sal = VNGenerateAttentionBasedSaliencyImageRequest()
    var reqs: [VNRequest] = [humans, faces, text, cls, aes, sal]
    if wantPrint { reqs.append(fp) }
    do { try handler.perform(reqs) } catch { out["error"] = "\(error)"; return out }
    out["humans"] = (humans.results ?? []).map { ["b": box($0.boundingBox), "c": Double($0.confidence)] }
    out["faces"] = (faces.results ?? []).map { ["b": box($0.boundingBox), "c": Double($0.confidence)] }
    out["text"] = (text.results ?? []).compactMap { o -> [String: Any]? in
        guard let t = o.topCandidates(1).first else { return nil }
        return ["s": t.string, "c": Double(t.confidence), "b": box(o.boundingBox)] }
    out["labels"] = (cls.results ?? []).filter { $0.confidence > 0.05 }.prefix(15).map { [$0.identifier, Double($0.confidence)] }
    if let a = aes.results?.first { out["aesthetic"] = Double(a.overallScore); out["utility"] = a.isUtility }
    if let s = sal.results?.first { out["salient"] = (s.salientObjects ?? []).map { box($0.boundingBox) } }
    if wantPrint, let f = fp.results?.first {
        let n = f.elementCount
        var v = [Float](repeating: 0, count: n)
        f.data.withUnsafeBytes { raw in
            if f.elementType == .float { for i in 0..<n { v[i] = raw.load(fromByteOffset: i*4, as: Float.self) } }
        }
        out["print"] = v.map { Double($0) }
    }
    return out
}

var args = Array(CommandLine.arguments.dropFirst())
let wantPrint = args.contains("--print"); args.removeAll { $0 == "--print" }
if args.isEmpty { while let l = readLine() { if !l.isEmpty { args.append(l) } } }
for p in args {
    let r = analyze(p, wantPrint: wantPrint)
    if let d = try? JSONSerialization.data(withJSONObject: r), let s = String(data: d, encoding: .utf8) { print(s); fflush(stdout) }
}
