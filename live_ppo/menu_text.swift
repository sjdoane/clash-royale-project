import Foundation
import Vision

let data = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
try VNImageRequestHandler(data: data).perform([request])
let rows: [[String: Any]] = (request.results ?? []).compactMap { item in
    guard let text = item.topCandidates(1).first?.string else { return nil }
    return ["text": text, "x": item.boundingBox.midX, "y": 1 - item.boundingBox.midY]
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: rows))
