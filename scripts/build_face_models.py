"""Build the TensorRT FP16 engines for employee recognition (run once on the device).

Inputs in data/models/face/ (downloaded from the model authors):
  det_10g.onnx                InsightFace buffalo_l SCRFD-10G with 5 landmarks (input 640x640)
  w600k_r50.onnx              InsightFace buffalo_l ArcFace R50 (WebFace600K), 112x112 -> 512-d
  osnet_x0_25_msmt17.pth      OSNet-x0.25 person re-ID (Kaiyang Zhou, MSMT17), 256x128 -> 512-d
Outputs: scrfd_10g.engine, arcface_r50.engine, osnet_x0_25.engine (and osnet_x0_25.onnx).

Usage: python scripts/build_face_models.py [--only scrfd,arcface,osnet]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
FACE = ROOT / "data" / "models" / "face"
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"


# --- OSNet (Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification", torchreid layout) -------
class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    def __init__(self, cin, reduction=16):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(cin, cin // reduction, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(cin // reduction, cin, 1, bias=True)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        return x * self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))


class OSBlock(nn.Module):
    def __init__(self, cin, cout, reduction=4):
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2a = LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(2)])
        self.conv2c = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(3)])
        self.conv2d = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(4)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + self.gate(self.conv2c(x1)) + \
            self.gate(self.conv2d(x1))
        identity = self.downsample(x) if self.downsample is not None else x
        return self.relu(self.conv3(x2) + identity)


class OSNet(nn.Module):
    """Eval forward returns the 512-d feature (before the classifier), as torchreid does."""

    def __init__(self, num_classes, layers=(2, 2, 2), channels=(16, 64, 96, 128), feature_dim=512):
        super().__init__()
        self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._layer(layers[0], channels[0], channels[1], True)
        self.conv3 = self._layer(layers[1], channels[1], channels[2], True)
        self.conv4 = self._layer(layers[2], channels[2], channels[3], False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(feature_dim, num_classes)

    @staticmethod
    def _layer(n, cin, cout, reduce):
        blocks = [OSBlock(cin, cout)] + [OSBlock(cout, cout) for _ in range(1, n)]
        if reduce:
            blocks.append(nn.Sequential(Conv1x1(cout, cout), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.maxpool(self.conv1(x))))))
        return self.fc(torch.flatten(self.global_avgpool(x), 1))


def export_osnet():
    sd = torch.load(FACE / "osnet_x0_25_msmt17.pth", map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    net = OSNet(sd["classifier.weight"].shape[0])
    net.load_state_dict(sd, strict=True)   # proves the architecture matches the checkpoint exactly
    net.eval()
    out = FACE / "osnet_x0_25.onnx"
    torch.onnx.export(net, torch.randn(1, 3, 256, 128), str(out), input_names=["input"], output_names=["feat"],
                      dynamic_axes={"input": {0: "b"}, "feat": {0: "b"}}, opset_version=17, dynamo=False)
    print("exported", out, flush=True)
    return out


def trtexec(onnx: Path, engine: Path, shapes: tuple[str, str, str] | None, workspace_mb: int = 64):
    """Small workspace + optimisation level 1: builds next to the running service (whose GPU memory is in use);
    tactics that don't fit are skipped (trtexec logs them as out-of-memory errors and still passes)."""
    cmd = [TRTEXEC, f"--onnx={onnx}", f"--saveEngine={engine}", "--fp16", f"--memPoolSize=workspace:{workspace_mb}M",
           "--builderOptimizationLevel=1", "--skipInference"]
    if shapes:
        cmd += [f"--minShapes={shapes[0]}", f"--optShapes={shapes[1]}", f"--maxShapes={shapes[2]}"]
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or "PASSED" not in r.stdout or not engine.exists():
        print(r.stdout[-3000:], r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"trtexec failed for {onnx.name}")
    print("built", engine, f"{engine.stat().st_size / 1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="scrfd,arcface,osnet")
    only = set(ap.parse_args().only.split(","))
    if "osnet" in only:
        trtexec(export_osnet(), FACE / "osnet_x0_25.engine",
                ("input:1x3x256x128", "input:4x3x256x128", "input:8x3x256x128"))
    if "scrfd" in only:
        trtexec(FACE / "det_10g.onnx", FACE / "scrfd_10g.engine",
                ("input.1:1x3x320x320", "input.1:1x3x320x320", "input.1:1x3x640x640"), workspace_mb=32)
    if "arcface" in only:
        trtexec(FACE / "w600k_r50.onnx", FACE / "arcface_r50.engine",
                ("input.1:1x3x112x112", "input.1:4x3x112x112", "input.1:8x3x112x112"))


if __name__ == "__main__":
    main()
