#!/usr/bin/env python3
"""Exports XFeat's network to ONNX for OpenCV DNN (src/frontend/xfeat.cpp).

XFeat (Potje et al., CVPR 2024): https://github.com/verlab/accelerated_features, Apache-2.0 code and
weights. Needs a checkout of that repository (weights/xfeat.pt and modules/) and torch + onnxruntime
for the check. Tested with commit e92685f, torch 2.15 (CPU), Python 3.12.

  python scripts/export_xfeat.py --xfeat-dir ~/accelerated_features --out models/xfeat.onnx

The model has a fixed input (1 x 1 x 480 x 640 grayscale, 0-255; the network normalizes it) and three
outputs: feats (1 x 64 x 60 x 80), keypoints (1 x 65 x 60 x 80, logits), heatmap (1 x 1 x 60 x 80). The
post-processing (softmax, non-maximum suppression, descriptor sampling) is done by the caller. The only
change to the reference network is Tensor.unfold -> pixel_unshuffle, which gives identical values and
exports cleanly.
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xfeat-dir", required=True, help="checkout of verlab/accelerated_features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    args = ap.parse_args()
    sys.path.insert(0, args.xfeat_dir)
    from modules.model import XFeatModel

    class Backbone(XFeatModel):
        def forward(self, x):
            x = self.norm(x.mean(dim=1, keepdim=True))
            x1 = self.block1(x)
            x2 = self.block2(x1 + self.skip1(x))
            x3 = self.block3(x2)
            x4 = self.block4(x3)
            x5 = self.block5(x4)
            x4 = F.interpolate(x4, (x3.shape[-2], x3.shape[-1]), mode="bilinear")
            x5 = F.interpolate(x5, (x3.shape[-2], x3.shape[-1]), mode="bilinear")
            feats = self.block_fusion(x3 + x4 + x5)
            return feats, self.keypoint_head(F.pixel_unshuffle(x, 8)), self.heatmap_head(feats)

    reference = XFeatModel().eval()
    reference.load_state_dict(torch.load(f"{args.xfeat_dir}/weights/xfeat.pt", map_location="cpu"))
    net = Backbone().eval()
    net.load_state_dict(reference.state_dict())
    torch.manual_seed(0)
    x = torch.rand(1, 1, args.height, args.width) * 255
    with torch.no_grad():
        expected, got = reference(x), net(x)
    print("unfold vs pixel_unshuffle, max difference:", [float((a - b).abs().max()) for a, b in zip(expected, got)])
    torch.onnx.export(net, x, args.out, input_names=["image"], output_names=["feats", "keypoints", "heatmap"],
                      opset_version=17, dynamo=False)
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: exported without the check")
        return
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"image": x.numpy()})
    print("onnxruntime vs torch, max difference:", [float(np.abs(a - b.detach().numpy()).max()) for a, b in zip(outputs, expected)])


if __name__ == "__main__":
    main()
