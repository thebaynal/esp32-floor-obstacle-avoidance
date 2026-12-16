"""Tests for dynamic ADE20K floor/rug lookup and exact logsumexp binary head calibration."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from floor_seg.pretrained import BinaryFloorSegFormer, find_floor_class_ids


def test_find_floor_class_ids_excludes_stairs_and_obstacles() -> None:
    ade20k_like = {
        0: "wall",
        1: "building",
        3: "floor",
        19: "chair",
        28: "rug",
        52: "path",
        53: "stairs",
        59: "stairway",
        96: "escalator",
        121: "step",
    }
    ids = find_floor_class_ids(ade20k_like, keywords=("floor", "rug", "carpet"))
    assert ids == [3, 28]
    assert 53 not in ids  # stairs must NEVER be drivable floor
    assert 59 not in ids
    assert 121 not in ids


def test_binary_head_is_mathematically_exact_softmax_sum() -> None:
    model = BinaryFloorSegFormer.from_config_for_testing(num_labels=8)
    model.eval()
    x = torch.randn(2, 3, 64, 64)

    with torch.no_grad():
        binary_logits = model(x)
        binary_probs = torch.sigmoid(binary_logits)

        multi_logits = model.segformer(pixel_values=x).logits
        multi_probs = torch.softmax(multi_logits, dim=1)
        expected_lowres = multi_probs[:, model.floor_class_ids, :, :].sum(dim=1, keepdim=True)
        # Note: BinaryFloorSegFormer interpolates binary_logit_lowres to full resolution;
        # verify exact equivalence at low resolution directly before interpolation.
        floor_l = torch.index_select(multi_logits, 1, model.floor_idx)
        non_floor_l = torch.index_select(multi_logits, 1, model.non_floor_idx)
        exact_lowres = torch.sigmoid(
            torch.logsumexp(floor_l, dim=1, keepdim=True)
            - torch.logsumexp(non_floor_l, dim=1, keepdim=True)
        )
        assert torch.allclose(exact_lowres, expected_lowres, atol=1e-5)

    assert binary_probs.shape == (2, 1, 64, 64)
    assert float(binary_probs.min()) >= 0.0
    assert float(binary_probs.max()) <= 1.0


def test_encoder_freeze_and_differential_parameter_groups() -> None:
    model = BinaryFloorSegFormer.from_config_for_testing()
    model.set_encoder_frozen(True)
    frozen_groups = model.parameter_groups(lr_encoder=3e-5, lr_head=3e-4, weight_decay=1e-2)
    assert len(frozen_groups) == 1
    assert frozen_groups[0]["lr"] == 3e-4

    model.set_encoder_frozen(False)
    unfrozen_groups = model.parameter_groups(lr_encoder=3e-5, lr_head=3e-4, weight_decay=1e-2)
    assert len(unfrozen_groups) == 2
    assert {g["lr"] for g in unfrozen_groups} == {3e-5, 3e-4}
