# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for the fused 2-tap BF16 LiLiCorr grouped conv kernel."""

from __future__ import annotations

import mlx.core as mx
import pytest

from vmlx_engine.models.nemotron_lilicorr import GroupedConv


@pytest.mark.parametrize(
    ("n_rows", "dim", "block", "group_size"),
    [
        (8, 256, 8, 16),
        (16, 4096, 8, 16),
        (7, 512, 4, 32),
        (1, 128, 8, 16),
    ],
)
def test_lilicorr_fused_grouped_conv_is_bit_exact_bf16(
    n_rows: int, dim: int, block: int, group_size: int
):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    mx.random.seed(123)
    groups = dim // group_size
    weights = {
        "conv.base_kernel": mx.random.normal((2, 2, dim)).astype(mx.bfloat16),
        "conv.kernel_projection.weight": mx.random.normal((2 * 2 * groups, dim)).astype(
            mx.bfloat16
        ),
    }
    conv = GroupedConv(weights, "conv", block_size=block, taps=2, group_size=group_size)
    x = mx.random.normal((n_rows, dim)).astype(mx.bfloat16)
    delta = mx.random.normal((n_rows, 2, groups)).astype(mx.bfloat16)

    for side in (0, 1):
        conv.fused_metal = False
        y_ref = conv._convolve(x, delta, side)
        conv.fused_metal = True
        y_fused = conv._convolve(x, delta, side)
        mx.eval(y_ref, y_fused)
        assert y_fused.dtype == mx.bfloat16
        assert y_fused.shape == y_ref.shape
        diffs = int(mx.sum(y_ref.view(mx.uint16) != y_fused.view(mx.uint16)).item())
        assert diffs == 0
