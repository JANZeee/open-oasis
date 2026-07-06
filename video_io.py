"""read_video/write_video replacements via PyAV — new torchvision dropped them."""
import av
import numpy as np
import torch


def read_video(path, pts_unit="sec"):
    frames = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            frames.append(torch.from_numpy(f.to_ndarray(format="rgb24")))
    return torch.stack(frames), None, {}


def write_video(path, frames, fps=20):
    # frames: [T,H,W,C] uint8 tensor
    arr = frames.numpy() if isinstance(frames, torch.Tensor) else np.asarray(frames)
    with av.open(path, "w") as c:
        stream = c.add_stream("h264", rate=int(fps))
        stream.width = arr.shape[2]
        stream.height = arr.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for img in arr:
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                c.mux(pkt)
        for pkt in stream.encode():
            c.mux(pkt)
