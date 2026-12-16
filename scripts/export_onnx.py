#!/usr/bin/env python3
"""Export either a fine-tuned checkpoint OR zero-shot pre-trained SegFormer-B0 to ONNX.

Examples:
    # Export zero-shot pretrained model right away (0 training images needed!)
    python scripts/export_onnx.py --zero-shot --output exports/floor_seg_b0_zeroshot.onnx

    # Export fine-tuned checkpoint after training
    python scripts/export_onnx.py --checkpoint runs/segformer_b0_indoor_floor/best.pt --output exports/floor_seg_b0.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from floor_seg.config import load_config
from floor_seg.pretrained import BinaryFloorSegFormer, OnnxProbabilityWrapper


def export_model_to_onnx(
    model: BinaryFloorSegFormer,
    output_path: Path,
    input_width: int = 384,
    input_height: int = 288,
    opset: int = 17,
    verify_atol: float = 1e-3,
) -> float:
    """Export BinaryFloorSegFormer -> single-file ONNX outputting [1, 1, H, W] probabilities.

    Returns max absolute difference between PyTorch and ONNX Runtime outputs.
    """
    model = model.to("cpu").eval()
    wrapper = OnnxProbabilityWrapper(model).eval()
    dummy = torch.randn(1, 3, input_height, input_width, dtype=torch.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["floor_prob"],
    )
    # Use legacy TorchScript exporter (dynamo=False) when supported so weights stay embedded
    # in a single self-contained .onnx file without external .onnx.data sidecars.
    try:
        torch.onnx.export(wrapper, dummy, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(output_path), **export_kwargs)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["floor_prob"], {"pixel_values": dummy.numpy()})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > verify_atol:
        raise RuntimeError(
            f"ONNX numerical parity check failed: max_abs_diff={max_diff:.6f} > {verify_atol}"
        )
    return max_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export BinaryFloorSegFormer to ONNX with parity verification.")
    parser.add_argument("--config", default=Path("configs/finetune_pretrained.yaml"), type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Fine-tuned best.pt checkpoint")
    group.add_argument("--zero-shot", action="store_true", help="Export raw pre-trained ADE20K model directly")
    group.add_argument("--offline-test-model", action="store_true", help="Export tiny offline test model")
    parser.add_argument("--output", default=Path("exports/floor_seg_b0.onnx"), type=Path)
    parser.add_argument("--opset", default=17, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    in_w, in_h = cfg.model.input_width, cfg.model.input_height

    if args.offline_test_model:
        model = BinaryFloorSegFormer.from_config_for_testing()
    elif args.zero_shot:
        print(f"Loading zero-shot pre-trained model: {cfg.model.pretrained_id}...")
        model = BinaryFloorSegFormer.from_pretrained(
            pretrained_id=cfg.model.pretrained_id,
            floor_keywords=cfg.model.floor_label_keywords,
        )
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        in_w = int(ckpt.get("input_width", in_w))
        in_h = int(ckpt.get("input_height", in_h))
        if ckpt.get("offline_test_model", False):
            model = BinaryFloorSegFormer.from_config_for_testing(
                floor_class_ids=ckpt.get("floor_class_ids")
            )
        else:
            model = BinaryFloorSegFormer.from_pretrained(pretrained_id=ckpt["pretrained_id"])
        model.load_state_dict(ckpt["state_dict"])

    max_diff = export_model_to_onnx(
        model=model,
        output_path=args.output,
        input_width=in_w,
        input_height=in_h,
        opset=args.opset,
    )
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX model: {args.output} ({size_mb:.2f} MB)")
    print(f"Verified PyTorch vs ONNX Runtime parity: max_abs_diff = {max_diff:.6f}")


if __name__ == "__main__":
    main()
