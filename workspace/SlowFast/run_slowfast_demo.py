import argparse
import os

import torch
import torchvision
from pytorchvideo.models.hub import slowfast_r50


def load_clip(video_path: str, num_frames: int = 32, alpha: int = 4):
    video, _, _ = torchvision.io.read_video(video_path, pts_unit="sec")
    if video.numel() == 0:
        raise RuntimeError(f"No frames decoded from {video_path}")

    video = video.float() / 255.0
    total_frames = video.shape[0]
    if total_frames >= num_frames:
        indices = torch.linspace(0, total_frames - 1, num_frames).long()
        video = video.index_select(0, indices)
    else:
        padding = video[-1:].repeat(num_frames - total_frames, 1, 1, 1)
        video = torch.cat([video, padding], dim=0)

    # T,H,W,C -> C,T,H,W
    video = video.permute(3, 0, 1, 2)
    fast_pathway = video
    slow_pathway = video[:, ::alpha, :, :]
    return [slow_pathway.unsqueeze(0), fast_pathway.unsqueeze(0)]


def main():
    parser = argparse.ArgumentParser(description="Run SlowFast on a video file")
    parser.add_argument("--video", default=os.path.join("..", "datasets", "moderate-crowds", "26920-361107878.mp4"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        raise SystemExit(f"Video not found: {args.video}")

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    print("Loading pretrained SlowFast R50...")
    model = slowfast_r50(pretrained=True).eval().to(args.device)

    print(f"Decoding video: {args.video}")
    inputs = load_clip(args.video)
    inputs = [tensor.to(args.device) for tensor in inputs]

    try:
        with torch.no_grad():
            logits = model(inputs)
    except torch.OutOfMemoryError:
        if args.device.startswith("cuda"):
            print("CUDA ran out of memory, retrying on CPU...")
            torch.cuda.empty_cache()
            model = model.to("cpu")
            inputs = [tensor.to("cpu") for tensor in inputs]
            with torch.no_grad():
                logits = model(inputs)
        else:
            raise

    scores = torch.softmax(logits, dim=1)[0]
    values, indices = torch.topk(scores, 5)

    print("\nTop-5 class indices:")
    for idx, score in zip(indices.tolist(), values.tolist()):
        print(f"  class_{idx}: {score:.4f}")


if __name__ == "__main__":
    main()