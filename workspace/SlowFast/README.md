# SlowFast Setup

This folder sets up an inference-only SlowFast workflow using PyTorchVideo.

## Install

```bash
cd /home/ubuntu/dacra_milton/workspace/SlowFast
chmod +x setup_slowfast.sh
./setup_slowfast.sh
```

## Run

```bash
cd /home/ubuntu/dacra_milton/workspace/SlowFast
/bin/python3 run_slowfast_demo.py --video ../datasets/moderate-crowds/26920-361107878.mp4
```

## Notes

- The first run downloads pretrained SlowFast weights.
- This is action recognition, not pose estimation.
- The demo prints top class indices; a label map can be added later if you want named Kinetics classes.