import AVFoundation
import AppKit

guard CommandLine.arguments.count >= 3 else {
    fputs("Usage: extract_video_frames.swift <video> <output_dir> [frame ...]\n", stderr)
    exit(2)
}

let videoURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
let requestedFrames = CommandLine.arguments.dropFirst(3).compactMap { Int($0) }
let asset = AVURLAsset(url: videoURL)
guard let track = asset.tracks(withMediaType: .video).first else {
    fputs("No video track found.\n", stderr)
    exit(1)
}
let fps = max(Double(track.nominalFrameRate), 1.0)
let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero
try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)

for frame in requestedFrames {
    let time = CMTime(seconds: Double(frame) / fps, preferredTimescale: 60000)
    var actual = CMTime.zero
    let cgImage = try generator.copyCGImage(at: time, actualTime: &actual)
    let image = NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
    guard let data = image.tiffRepresentation,
          let bitmap = NSBitmapImageRep(data: data),
          let png = bitmap.representation(using: .png, properties: [:]) else {
        fputs("Could not encode frame \(frame).\n", stderr)
        exit(1)
    }
    let destination = outputURL.appendingPathComponent(String(format: "frame_%03d.png", frame))
    try png.write(to: destination)
    print("frame=\(frame) actual=\(CMTimeGetSeconds(actual)) size=\(cgImage.width)x\(cgImage.height)")
}
