"""PyAV video I/O for the presentation and evaluation layers."""
from pathlib import Path

import av
import numpy as np
import torch


def read_video(path, pts_unit="sec"):
    frames = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            frames.append(torch.from_numpy(f.to_ndarray(format="rgb24")))
    return torch.stack(frames), None, {}


def probe_video(path):
    """Decode a video and return codec metadata plus first/last RGB frames."""
    first = last = None
    count = 0
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        info = {
            "codec": stream.codec_context.name,
            "pix_fmt": stream.codec_context.pix_fmt,
            "width": stream.width,
            "height": stream.height,
            "fps": float(stream.average_rate),
        }
        for frame in c.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            if first is None:
                first = rgb
            last = rgb
            count += 1
    info["frames"] = count
    return info, first, last


def write_video(path, frames, fps=20, verify=True):
    """Write [T,H,W,C] RGB uint8 as H.264/yuv420p and optionally verify it.

    OpenCV's ``mp4v`` writer produced standards-compliant MPEG-4 Part 2 files,
    but some macOS hardware-decoder paths displayed them as a solid green frame.
    H.264 with 8-bit yuv420p is the broadly compatible path for QuickTime,
    browsers and common mobile players.
    """
    arr = frames.numpy() if isinstance(frames, torch.Tensor) else np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] != 3 or len(arr) == 0:
        raise ValueError(f"expected non-empty [T,H,W,3] frames, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    if arr.shape[1] % 2 or arr.shape[2] % 2:
        raise ValueError("H.264 yuv420p requires even frame width and height")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 写临时文件并在验证后原子替换。除了避免留下半个 MP4，这也会更新 inode，
    # 防止 macOS Quick Look 沿用同一路径旧 mp4v 文件的绿色缩略图缓存。
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    tmp.unlink(missing_ok=True)
    try:
        with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as c:
            stream = c.add_stream("h264", rate=int(fps))
            stream.width = arr.shape[2]
            stream.height = arr.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}
            for img in arr:
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                for pkt in stream.encode(frame):
                    c.mux(pkt)
            for pkt in stream.encode():
                c.mux(pkt)

        info, first, last = probe_video(tmp)
        if verify:
            if info["codec"] != "h264" or info["pix_fmt"] != "yuv420p":
                raise RuntimeError(f"unexpected output format: {info}")
            if info["frames"] != len(arr):
                raise RuntimeError(f"video frame count mismatch: {info['frames']} != {len(arr)}")
            first_mae = float(np.abs(first.astype(np.int16) - arr[0].astype(np.int16)).mean())
            last_mae = float(np.abs(last.astype(np.int16) - arr[-1].astype(np.int16)).mean())
            info["verification_mae_max"] = round(max(first_mae, last_mae), 3)
            if info["verification_mae_max"] > 20.0:
                raise RuntimeError(f"video round-trip color error is too large: {info}")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return info
