"""Unit tests for DeepSeek-V4.1-Flash-1214-JANGHT1.4 prefill, 1M-context Indexer, and linear RAM cache."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def test_jangt_and_jangh_prefill_int8_no_nax_fallback():
    """On non-NAX hardware (VMLX_EMULATE_NO_NAX=1), INT8 NAX prefill kernels cleanly return None."""
    prev = os.environ.get("VMLX_EMULATE_NO_NAX")
    os.environ["VMLX_EMULATE_NO_NAX"] = "1"
    try:
        from vmlx_engine import chip_caps
        if hasattr(chip_caps, "get_chip_caps") and hasattr(chip_caps.get_chip_caps, "cache_clear"):
            chip_caps.get_chip_caps.cache_clear()
        from vmlx_engine.jangh.prefill_int8 import enabled as jangh_enabled
        from vmlx_engine.jangt.prefill_int8 import enabled as jangt_enabled

        assert jangh_enabled() is False
        assert jangt_enabled() is False
    finally:
        if prev is None:
            os.environ.pop("VMLX_EMULATE_NO_NAX", None)
        else:
            os.environ["VMLX_EMULATE_NO_NAX"] = prev
        from vmlx_engine import chip_caps
        if hasattr(chip_caps, "get_chip_caps") and hasattr(chip_caps.get_chip_caps, "cache_clear"):
            chip_caps.get_chip_caps.cache_clear()


def test_dsa_decode_index_scores_q4_and_q4_cand_exact():
    """Verify packed-Q4 full-T and gathered-candidate DSA index score kernels match BF16 reference."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return
    from vmlx_engine.metal.dsa_index_scores import (
        dsa_decode_index_scores_q4,
        dsa_decode_index_scores_q4_cand,
    )

    mx.random.seed(42)
    S, H, D, T = 4, 32, 128, 256
    q = (mx.random.normal((1, S, H, D)) * 0.25).astype(mx.bfloat16)
    k_bf = (mx.random.normal((T, D)) * 0.25).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(k_bf, group_size=64, bits=4)
    k_deq = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
    w = (mx.random.normal((1, S, H)) * 0.1).astype(mx.float32)
    lens = mx.array([240, 248, 252, 256], dtype=mx.int32)
    mx.eval(q, wq, sc, bi, k_deq, w, lens)

    # Reference: sum_h w[s, h] * relu(q[s, h] . k_deq[t])
    qf = q[0].astype(mx.float32)  # [S, H, D]
    dots = mx.einsum("shd,td->sht", qf, k_deq)
    ref = mx.sum(mx.maximum(dots, 0.0) * w[0, :, :, None], axis=1)  # [S, T]
    mask = mx.arange(T)[None, :] < lens[:, None]
    ref_masked = mx.where(mask, ref, -mx.inf)

    got_q4 = dsa_decode_index_scores_q4(q, wq[None], sc[None], bi[None], w, lens, T)
    assert got_q4 is not None and got_q4.shape == (S, T)
    mx.eval(got_q4, ref_masked)
    g_np = np.asarray(got_q4)
    r_np = np.asarray(ref_masked)
    assert np.array_equal(np.isneginf(g_np), np.isneginf(r_np))
    fin = np.isfinite(r_np)
    max_err = float(np.max(np.abs(g_np[fin] - r_np[fin])))
    assert max_err < 5e-3, f"q4 max_err={max_err}"

    # Candidate-gathered Q4 kernel (subset of rows + -1 invalid sentinels)
    cand_rows = mx.array(
        [[0, 5, 17, 239, 240, -1, 100, 12],
         [1, 6, 18, 247, 249, -1, 101, 13],
         [2, 7, 19, 251, 255, -1, 102, 14],
         [3, 8, 20, 255, 255, -1, 103, 15]],
        dtype=mx.int32,
    )
    got_cand = dsa_decode_index_scores_q4_cand(q, wq[None], sc[None], bi[None], w, cand_rows, lens, T)
    assert got_cand is not None and got_cand.shape == (S, 8)
    mx.eval(got_cand)
    gc_np = np.asarray(got_cand)
    cr_np = np.asarray(cand_rows)
    for si in range(S):
        for ci in range(8):
            row_id = int(cr_np[si, ci])
            if row_id < 0 or row_id >= int(lens[si].item()):
                assert np.isneginf(gc_np[si, ci]), f"Expected -inf at ({si},{ci}), got {gc_np[si, ci]}"
            else:
                assert abs(float(gc_np[si, ci]) - float(r_np[si, row_id])) < 5e-3


def test_dsv41_linear_ram_superseding_and_ssd_rewind():
    """Verify RAM+SSD mode keeps DeepseekV41Cache RAM strictly linear (sys + latest tip) while preserving SSD rewind."""
    try:
        import jang_tools.dsv4_1.mlx_model as mlx_model
    except Exception:
        return
    from vmlx_engine.block_disk_store import BlockDiskStore
    from vmlx_engine.paged_cache import PagedCacheManager
    from vmlx_engine.prefix_cache import BlockAwarePrefixCache

    def _make_caches(n_tokens: int):
        seq = mlx_model._SeqState()
        caches = [mlx_model.DeepseekV41Cache(seq, i, r) for i, r in enumerate((0, 2, 1))]
        seq.caches = caches
        w0 = mx.zeros((1, 128, 512), dtype=mx.bfloat16)
        for c in caches:
            c.window = w0
            if c._ratio:
                rows = n_tokens // c._ratio
                c.compress_kv.wq = mx.zeros((1, rows, 512 // 8), dtype=mx.uint32)
                c.compress_kv.scales = mx.ones((1, rows, 512 // 64), dtype=mx.bfloat16)
                c.compress_kv.biases = mx.zeros((1, rows, 512 // 64), dtype=mx.bfloat16)
                c.compress_kv.n = rows
                c.index_k.wq = mx.zeros((1, rows, 128 // 8), dtype=mx.uint32)
                c.index_k.scales = mx.ones((1, rows, 128 // 64), dtype=mx.bfloat16)
                c.index_k.biases = mx.zeros((1, rows, 128 // 64), dtype=mx.bfloat16)
                c.index_k.n = rows
        seq.pos = n_tokens
        seq.history = np.arange(n_tokens, dtype=np.int64)
        return caches

    def _states(caches):
        return [
            {
                "state": c.state,
                "meta_state": c.meta_state,
                "class_name": "DeepseekV41Cache",
                "compress_ratio": c.compress_ratio,
                "sliding_window": c.sliding_window,
            }
            for c in caches
        ]

    tmp = Path(tempfile.mkdtemp(prefix="vmlx_test_dsv41_lin_"))
    try:
        disk = BlockDiskStore(cache_dir=str(tmp / "ssd"), max_disk_gb=2.0)
        mgr = PagedCacheManager(
            block_size=64, max_blocks=512, disk_store=disk, disk_only=False, max_resident_bytes=1 << 30
        )
        bac = BlockAwarePrefixCache(object(), mgr)
        tokens = list(range(1000, 1000 + 4096))

        bac.store_cache("sys", tokens[:256], _states(_make_caches(256)), cache_type="system", defer_post_fence_gc=True)
        bac.release_cache("sys")
        for idx, n_tok in enumerate((530, 1042, 1555, 2070), 1):
            bac.store_cache(f"t{idx}", tokens[:n_tok], _states(_make_caches(n_tok)), cache_type="assistant", defer_post_fence_gc=True)
            bac.release_cache(f"t{idx}")
            time.sleep(0.15)
            n_tips = sum(
                1
                for b in mgr.cached_block_hash_to_block._cache.values()
                if b.cache_data is not None
                and any(isinstance(e, (tuple, list)) and e and e[0] == "deepseek_v4" for e in b.cache_data)
            )
            assert n_tips <= 2, f"Turn {idx}: expected <=2 resident DSV4.1 tips (sys+tip), got {n_tips}"

        # Rewind to superseded turn 2 (1042 tok) must still restore cleanly from SSD!
        ft, rem = bac.fetch_cache("rewind", tokens[:1042] + [999999])
        assert ft is not None and ft.num_tokens == 1042 and rem == [999999]
        rec = bac.reconstruct_cache(ft)
        bac.release_cache("rewind")
        assert rec is not None and int(rec[0].offset) == 1042
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_dsml_v41_and_r1_parsers_clean():
    """Verify DSMLV41ToolParser + DeepSeekR1ReasoningParser cleanly separate reasoning & tools with no leakage."""
    from vmlx_engine.reasoning.deepseek_r1_parser import DeepSeekR1ReasoningParser
    from vmlx_engine.tool_parsers.dsml_v41_tool_parser import DSMLV41ToolParser

    rp = DeepSeekR1ReasoningParser()
    reas, rest = rp.extract_reasoning("<think>Plan: inspect directory.</think>Done.")
    assert reas == "Plan: inspect directory." and rest == "Done."

    tp = DSMLV41ToolParser()
    sample = (
        '<｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="run_cmd">\n'
        '<｜DSML｜ parameter name="command" string="true">uname -m</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>'
    )
    res = tp.extract_tool_calls(sample)
    assert len(res.tool_calls) == 1
    tc0 = res.tool_calls[0]
    name0 = tc0.get("name") if isinstance(tc0, dict) else getattr(tc0, "name", "")
    args0 = tc0.get("arguments") if isinstance(tc0, dict) else getattr(tc0, "arguments", "")
    assert name0 == "run_cmd", f"got {tc0}"
    assert "uname -m" in str(args0), f"got {tc0}"
    assert "｜DSML｜" not in (res.content or "")


if __name__ == "__main__":
    test_jangt_and_jangh_prefill_int8_no_nax_fallback()
    print("PASS: test_jangt_and_jangh_prefill_int8_no_nax_fallback")
    test_dsa_decode_index_scores_q4_and_q4_cand_exact()
    print("PASS: test_dsa_decode_index_scores_q4_and_q4_cand_exact")
    test_dsv41_linear_ram_superseding_and_ssd_rewind()
    print("PASS: test_dsv41_linear_ram_superseding_and_ssd_rewind")
    test_dsml_v41_and_r1_parsers_clean()
    print("PASS: test_dsml_v41_and_r1_parsers_clean")
