"""JANGT prefill: MLX/JANGH NAX gather matmul with a trellis tile loader (vMLX, INTERNAL).

Text-derived from vmlx_engine.jangh.kernels._NAX_IMPL (same tiling, expert segmentation, sg_active, store); only the
weight pointer (uint32 rows of W words), the fp32 row scales and the tile loader change. JTBlockLoader: 128 threads
fill a 64-row x 64-col bf16 tile; thread = (row, half): 32 columns = two 16-column sub-chunks, each decoded with the
decode kernels' window logic (loop-invariant sub-word shift, static step shifts) and normalized: (raw - mu) * isd * s_row.
"""
from __future__ import annotations

import functools

import mlx.core as mx

from vmlx_engine.jangh import kernels as JK
from vmlx_engine.jangt import moe_kernels as MK
from vmlx_engine.jangt import v2l as VL
from vmlx_engine.jangt.v2core import MASK, ORB


def _tag(K) -> str:
    return str(K).replace(".", "p")


def _loader(K, L: int, W: int) -> str:
    mu, isd = VL.code_stats(L, K); so = VL.step_offsets(K, 9); MU = VL.MULTS[K]; mk = (1 << L) - 1
    PL16 = int(VL.step_offsets(K, 17)[16]) // 2          # bits per 16 columns (8 steps)
    M2 = MASK | (MASK << 16); O2 = ORB | (ORB << 16)
    # sub-chunk starts are multiples of PL16 bits, the same shift set as the decode lanes: one window rule for every K
    # (K=1/1.5: 2 words realigned into a0; K=2.5/3: 3 words into a0/a1; K=2: static) -> moe_kernels._window
    from vmlx_engine.jangt.moe_kernels import _step_extract, _window_load
    ld = _window_load(K, L, lambda i: f"r[wi + {i}]" if i else "r[wi]")
    steps = []
    for j in range(8):
        ex = _step_extract(int(so[j]), L)
        steps.append(f"{{ uint s = ({ex}) & {mk}u; half2 v = as_type<half2>(((s * {MU}u) & {M2}u) | {O2}u);"
                     f" d[{2*j}] = T(fma(float(v.x), sc0, bi0));"
                     f" d[{2*j+1}] = T(fma(float(v.y), sc1, bi1)); }}")
    body = " ".join(steps)
    return f'''
template <typename T, short BROWS, short BCOLS, short dst_ld, short tgp_size>
struct JTBlockLoader_K{_tag(K)} {{
  static_assert(BCOLS == 64 && tgp_size == 128, "JANGT loader: 64-column tiles, 128 threads");
  const short thread_idx; const short bi; const short hf;
  threadgroup T* dst; const device uint32_t* src; float sc0; float bi0; float sc1; float bi1; uint bitpos;
  JTBlockLoader_K{_tag(K)}(const device uint32_t* src_, const device float* scales_, const int src_ld_,
                threadgroup T* dst_, ushort simd_group_id, ushort simd_lane_id)
      : thread_idx(simd_group_id * 32 + simd_lane_id), bi(thread_idx / 2), hf(thread_idx % 2),
        dst(dst_ + bi * dst_ld + hf * 32), src(src_ + size_t(bi) * {W}), bitpos(uint(hf) * {2 * PL16}u) {{
    float s_row = (bi < BROWS) ? scales_[bi] : 0.0f;
    sc0 = {float(isd[0])}f * s_row;
    bi0 = {-float(mu[0])}f * sc0;
    sc1 = {float(isd[1])}f * s_row;
    bi1 = {-float(mu[1])}f * sc1;
  }}
  METAL_FUNC void sub_(uint b, threadgroup T* d) const {{
    const device uint32_t* r = src; uint wi = b >> 5; uint sh = b & 31u; (void)sh;
    {ld}
    {body}
  }}
  void load_unsafe() const {{ if (bi >= BROWS) return; sub_(bitpos, dst); sub_(bitpos + {PL16}u, dst + 16); }}
  void load_safe(short2 src_tile_dim) const {{
    if (bi >= BROWS) return;
    if (bi >= src_tile_dim.y) {{ for (short i = 0; i < 32; i++) dst[i] = T(0); return; }}
    sub_(bitpos, dst); sub_(bitpos + {PL16}u, dst + 16);
  }}
  void next() {{ bitpos += {4 * PL16}u; }}
}};
'''


def _loader_steel(K, L: int, W: int) -> str:
    """Metal 3 non-NAX (M1-M4) 32x32 trellis tile loader for JK._STEEL_IMPL (64 threads = 2 per row x 16 cols)."""
    mu, isd = VL.code_stats(L, K); so = VL.step_offsets(K, 9); MU = VL.MULTS[K]; mk = (1 << L) - 1
    PL16 = int(VL.step_offsets(K, 17)[16]) // 2
    M2 = MASK | (MASK << 16); O2 = ORB | (ORB << 16)
    from vmlx_engine.jangt.moe_kernels import _step_extract, _window_load
    ld = _window_load(K, L, lambda i: f"r[wi + {i}]" if i else "r[wi]")
    steps = []
    for j in range(8):
        ex = _step_extract(int(so[j]), L)
        steps.append(f"{{ uint s = ({ex}) & {mk}u; half2 v = as_type<half2>(((s * {MU}u) & {M2}u) | {O2}u);"
                     f" d[{2*j}] = T(fma(float(v.x), sc0, bi0));"
                     f" d[{2*j+1}] = T(fma(float(v.y), sc1, bi1)); }}")
    body = " ".join(steps)
    return f'''
template <typename T, short BROWS, short BCOLS, short dst_ld, short tgp_size>
struct JTBlockLoader32_K{_tag(K)} {{
  static_assert(BCOLS == 32 && tgp_size == 64, "JANGT steel loader: 32-column tiles, 64 threads");
  const short thread_idx; const short bi; const short hf;
  threadgroup T* dst; const device uint32_t* src; float sc0; float bi0; float sc1; float bi1; uint bitpos;
  JTBlockLoader32_K{_tag(K)}(const device uint32_t* src_, const device float* scales_, const int src_ld_,
                threadgroup T* dst_, ushort simd_group_id, ushort simd_lane_id)
      : thread_idx(simd_group_id * 32 + simd_lane_id), bi(thread_idx / 2), hf(thread_idx % 2),
        dst(dst_ + bi * dst_ld + hf * 16), src(src_ + size_t(bi) * {W}), bitpos(uint(hf) * {PL16}u) {{
    float s_row = (bi < BROWS) ? scales_[bi] : 0.0f;
    sc0 = {float(isd[0])}f * s_row;
    bi0 = {-float(mu[0])}f * sc0;
    sc1 = {float(isd[1])}f * s_row;
    bi1 = {-float(mu[1])}f * sc1;
  }}
  METAL_FUNC void sub_(uint b, threadgroup T* d) const {{
    const device uint32_t* r = src; uint wi = b >> 5; uint sh = b & 31u; (void)sh;
    {ld}
    {body}
  }}
  void load_unsafe() const {{ if (bi >= BROWS) return; sub_(bitpos, dst); }}
  void load_safe(short2 src_tile_dim) const {{
    if (bi >= BROWS) return;
    if (bi >= src_tile_dim.y) {{ for (short i = 0; i < 16; i++) dst[i] = T(0); return; }}
    sub_(bitpos, dst);
  }}
  void next() {{ bitpos += {2 * PL16}u; }}
}};
'''


# The fused epilogue's activation in the JANGH NAX source (tq_act): clamped SiLU, limit from the runtime `lim` input.
_ACT_SILU = "  return (g / (1.0f + metal::fast::exp(-g))) * u;\n}"


def _act_suffix(act: str, alpha) -> str:
    """Symbol / kernel-name suffix of the activation: '' for the SiLU source (unchanged), '_oai<alpha>' /
    '_ink<caps>' otherwise (moe_kernels.act_tag)."""
    return "" if MK.check_act(act) == "silu" else MK.act_tag(act, 0.0, alpha)


def _impl(K, W: int, act: str = "silu", alpha=0.0) -> str:
    """act "oai" / "inkling": the fused epilogue computes that variant (moe_kernels.act_value_metal) after the same clamp
    (limit from the runtime `lim` input; Inkling passes 0, no clamp); its parameter (alpha / the soft caps) is compiled
    in."""
    s = JK._NAX_IMPL
    reps = [("tq_gather_qmm_nax(", f"jt_gather_qmm_nax_K{_tag(K)}("),
            ("const device uint32_t* wg, const device half* sg, const device uint32_t* wu, const device half* su,",
             "const device uint32_t* wg, const device float* sg, const device uint32_t* wu, const device float* su,"),
            ("using loader_w_t = TQBlockLoader<T, BN, BK, BK_padded, WM * WN * SIMD_SIZE, bits>;",
             f"using loader_w_t = JTBlockLoader_K{_tag(K)}<T, BN, BK, BK_padded, WM * WN * SIMD_SIZE>;"),
            ("const int K_w = K * bytes_per_pack / pack_factor;", f"const int K_w = {W};"),
            ("auto wgl = (const device uint8_t*)wg; auto wul = (const device uint8_t*)wu;", "auto wgl = wg; auto wul = wu;")]
    for a, b in reps:
        assert s.count(a) >= 1, a
        s = s.replace(a, b, 1)
    if MK.check_act(act) == "bailing":
        old_fn = (
            "METAL_FUNC float tq_act(float g, float u, float lim) {\n"
            "  if (lim > 0.0f) { g = metal::min(g, lim); u = metal::clamp(u, -lim, lim); }\n"
            "  return (g / (1.0f + metal::fast::exp(-g))) * u;\n"
            "}"
        )
        new_fn = (
            "METAL_FUNC float tq_act(float g, float u, float lim) {\n"
            "  float sg = g / (1.0f + metal::fast::exp(-g));\n"
            "  if (lim > 0.0f) { sg = metal::min(sg, lim); u = metal::clamp(u, -lim, lim); }\n"
            "  return sg * u;\n"
            "}"
        )
        assert s.count(old_fn) == 1, "tq_act bailing anchor"
        s = s.replace(old_fn, new_fn, 1)
    elif MK.check_act(act) != "silu":
        assert s.count(_ACT_SILU) == 1, "tq_act anchor"
        s = s.replace(_ACT_SILU, f"  return {MK.act_value_metal(act, alpha)};\n}}")
    # keep only the gather function (the radix helper + act are reused under new names to avoid symbol clashes)
    a = _act_suffix(act, alpha)
    s = s.replace("jangh_h32_radix", f"jt_h32_radix_K{_tag(K)}{a}").replace("tq_act(", f"jt_act_K{_tag(K)}{a}(")
    return s.replace(f"jt_gather_qmm_nax_K{_tag(K)}(", f"jt_gather_qmm_nax_K{_tag(K)}{a}(", 1)


def _tail_args(expert: bool, h32: bool) -> str:
    """Trailing template arguments of the expert-aligned schedule (tiles never span two experts: JK.expert_tile_plan)
    and of the H32 output epilogue (rotate the activations for a JANGH down unit before the store)."""
    return (", expert_offsets, tile_offsets, meta[3]" if expert else "") + (", scale[0]" if h32 else "")


def _tail_inputs(expert: bool, h32: bool) -> list:
    return (["expert_offsets", "tile_offsets"] if expert else []) + (["scale"] if h32 else [])


def _variant(fused: bool, expert: bool, h32: bool) -> str:
    return f"{'fused' if fused else 'single'}{'_et' if expert else ''}{'_h32' if h32 else ''}"


@functools.lru_cache(maxsize=None)
def _kernel(K, W: int, fused: bool, tname: str, expert: bool = False, h32: bool = False, act: str = "silu",
            alpha=0.0):
    a = _act_suffix(act, alpha)
    header = JK._mlx_headers(["steel/gemm/gemm.h", "steel/gemm/nax.h", "steel/gemm/loader.h", "quantized_nax.h"]) + \
        _loader(K, 12, W) + _impl(K, W, act, alpha)
    src = f'''
  constexpr int BK_padded = (64 + 16 / sizeof({tname}));
  threadgroup {tname} Wg[64 * BK_padded];
  threadgroup {tname} Wu[{'64' if fused else '1'} * BK_padded];
  jt_gather_qmm_nax_K{_tag(K)}{a}<{tname}, 2, {'true' if fused else 'false'}, {'true' if expert else 'false'}, {'true' if h32 else 'false'}>(
      x, wg, sg, wu, su, indices, y, meta[0], meta[1], meta[2], lim[0], Wg, Wu,
      threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup{_tail_args(expert, h32)});
'''
    return mx.fast.metal_kernel(name=f"jt_qmm_nax_K{_tag(K)}_w{W}_{_variant(fused, expert, h32)}_{tname}{a}",
                                input_names=["x", "wg", "sg", "wu", "su", "indices", "meta", "lim"] + _tail_inputs(expert, h32),
                                output_names=["y"], header=header, source=src)


def _pad_idx(idx_sorted):
    idx = idx_sorted.astype(mx.uint32).reshape(-1)
    if idx.size < 8:
        idx = mx.concatenate([idx, mx.broadcast_to(idx[-1:], (8 - idx.size,))])
    return idx


def _launch(M: int, N: int, E: int, plan, rotate_output: bool):
    """meta, extra inputs and grid for the row-tiled (plan None) or expert-aligned schedule."""
    if plan is None:
        if rotate_output:
            raise ValueError("JANGT H32 output epilogue needs the expert-aligned schedule")
        return [], (M + 63) // 64, []
    starts, tiles = plan
    extra = [starts, tiles] + ([JK._h32_scale()] if rotate_output else [])
    return [E], (M + 63) // 64 + E, extra


def gather_qmm_sorted_jt(x, P: dict, idx_sorted, Pu: dict | None = None, limit: float = 0.0, plan=None,
                         rotate_output: bool = False, act: str = "silu", alpha=0.0):
    """x (M, K_in) bf16 rows sorted by expert, ROTATED basis; P = unit projection dict (packed (E,N,W), scale (E,N)).
    Returns (M, N) x.dtype. Outlier columns are NOT included (caller adds them). plan = JK.expert_tile_plan(idx, E):
    tiles never span two experts (the JANGH prefill schedule). rotate_output (fused bf16 + plan): the activations come
    back Hadamard-32 rotated, the input basis of a JANGH down unit. Fused (Pu given): act / alpha / limit select the
    SwiGLU variant (moe_kernels.act_value_metal; default clamped / plain SiLU)."""
    M, Kin = x.shape; E, N, W = P["packed"].shape
    idx = _pad_idx(idx_sorted)
    fused = Pu is not None
    if not JK.nax_available():
        g = gather_qmm_sorted_jt_steel(x, P, idx)
        if not fused:
            return g
        u = gather_qmm_sorted_jt_steel(x, Pu, idx)
        variant = MK.check_act(act)
        out = MK.act_mlx(g.astype(mx.float32), u.astype(mx.float32), variant, float(limit), MK.act_param(variant, alpha)).astype(x.dtype)
        if rotate_output:
            out = JK.h32_rows(out, x.dtype)
        return out
    meta_x, gy, extra = _launch(M, N, E, plan, rotate_output)
    variant = MK.check_act(act) if fused else "silu"         # a single-weight pass has no activation
    k = _kernel(P["K"], W, fused, JK._TNAME[x.dtype], plan is not None, bool(rotate_output),
                variant, MK.act_param(variant, alpha))
    return k(inputs=[x, P["packed"], P["scale"], Pu["packed"] if fused else P["packed"], Pu["scale"] if fused else P["scale"], idx,
                     mx.array([M, N, Kin] + meta_x, dtype=mx.int32), mx.array([float(limit)], dtype=mx.float32)] + extra,
             grid=(((N + 63) // 64) * 128, gy, 1), threadgroup=(128, 1, 1),
             output_shapes=[(M, N)], output_dtypes=[x.dtype])[0]


# ---------------------------------------------------------------------------------------------------------------
# Fused gate+up with OUTLIER COLUMNS IN THE EPILOGUE (2026-10-09). JANGT gate/up carry n_out (2-3) layer-wide raw-basis
# outlier input columns: g = W_g,rot . x_rot + Wout_g . x_raw[ocol] (same for u), and SwiGLU needs both sums BEFORE
# the activation, so the separate path ran gate and up as two NAX passes (+2 small gather_mm). Here the outlier term is
# added to the accumulator fragments right before tq_act: one pass reads x once and decodes both weight tiles.
# xo (M, NO) fp32 = x_raw[ocol] for the sorted rows; wog/wou (E, N, NO) = the bundle's own wout (fp16), widened per
# element (exact) -- no resident fp32 copy (2026-10-12: Naive kept 0.66 GiB of them, 2x the bundle's 0.35 GiB wout).
_EPI = """
    if constexpr (JT_NO > 0) {
      for (short f = 0; f < decltype(Gt)::kNumFrags; ++f)
        for (short e = 0; e < decltype(Gt)::kElemsPerFrag; ++e) {
          const short2 pos = BaseNAXFrag::get_coord(e);
          const int row = tm + (f / TN) * 16 + pos.y; const int col = tn + (f % TN) * 16 + pos.x;
          if (row < tgp_bm && col < tgp_bn) {
            const device float* xr_ = xo + size_t(y_row + row) * JT_NO;
            const size_t wb = (size_t(index) * N + y_col + col) * JT_NO;
            float ag = 0.0f, au = 0.0f;
            for (int j = 0; j < JT_NO; ++j) { ag += xr_[j] * float(wog[wb + j]); au += xr_[j] * float(wou[wb + j]); }
            Gt.val_frags[f][e] += ag; Ut.val_frags[f][e] += au;
          }
        }
    }
"""


def _impl_out(K, W: int, NO: int, wtname: str = "half", act: str = "silu", alpha=0.0) -> str:
    a = _act_suffix(act, alpha)
    s = _impl(K, W, act, alpha).replace(f"jt_gather_qmm_nax_K{_tag(K)}{a}(", f"jt_gather_qmm_nax_out_K{_tag(K)}_n{NO}{a}(", 1)
    s = s.replace(f"jt_h32_radix_K{_tag(K)}{a}", f"jt_h32_radix_K{_tag(K)}_o{NO}{a}").replace(
        f"jt_act_K{_tag(K)}{a}(", f"jt_act_K{_tag(K)}_o{NO}{a}(")
    a = "const int M, const int N, const int K, const float lim,"
    assert s.count(a) == 1
    s = s.replace(a, a + f" const device float* xo, const device {wtname}* wog, const device {wtname}* wou,")
    b = "    if (FUSED) {\n      for (short i = 0; i < decltype(Gt)::kNumFrags; i++)"
    assert s.count(b) == 1, "epilogue anchor"
    s = s.replace(b, _EPI + b)
    return s.replace("JT_NO", str(NO))  # literal: Metal forbids a program-scope constexpr here


@functools.lru_cache(maxsize=None)
def _kernel_out(K, W: int, NO: int, tname: str, expert: bool = False, h32: bool = False, wtname: str = "half",
                act: str = "silu", alpha=0.0):
    a = _act_suffix(act, alpha)
    header = JK._mlx_headers(["steel/gemm/gemm.h", "steel/gemm/nax.h", "steel/gemm/loader.h", "quantized_nax.h"]) + \
        _loader(K, 12, W) + _impl_out(K, W, NO, wtname, act, alpha)
    src = f"""
  constexpr int BK_padded = (64 + 16 / sizeof({tname}));
  threadgroup {tname} Wg[64 * BK_padded];
  threadgroup {tname} Wu[64 * BK_padded];
  jt_gather_qmm_nax_out_K{_tag(K)}_n{NO}{a}<{tname}, 2, true, {'true' if expert else 'false'}, {'true' if h32 else 'false'}>(
      x, wg, sg, wu, su, indices, y, meta[0], meta[1], meta[2], lim[0], xo, wog, wou, Wg, Wu,
      threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup{_tail_args(expert, h32)});
"""
    return mx.fast.metal_kernel(name=f"jt_qmm_nax_out_K{_tag(K)}_w{W}_n{NO}_{_variant(True, expert, h32)}_{tname}_wo{wtname}{a}",
                                input_names=["x", "wg", "sg", "wu", "su", "indices", "meta", "lim", "xo", "wog", "wou"]
                                + _tail_inputs(expert, h32),
                                output_names=["y"], header=header, source=src)


_WOUT_TNAME = {mx.float16: "half", mx.bfloat16: "bfloat16_t", mx.float32: "float"}


def gather_gate_up_sorted_jt(x, xo, Pg: dict, Pu: dict, idx_sorted, limit: float = 0.0, plan=None,
                             rotate_output: bool = False, act: str = "silu", alpha=0.0):
    """h = act(g, u) for expert-sorted rows in ONE NAX pass (act = SwiGLU, clamped at `limit` when > 0 like JANGH tq_act;
    act "oai" = SwiGLU-OAI with alpha, "inkling" = soft-capped with alpha = the caps; moe_kernels.act_value_metal). x (M, D) bf16 ROTATED rows; xo (M, NO) fp32 raw-basis
    outlier activations (NO = Pg n_out; gate and up share the layer-wide columns). Returns (M, I) bf16. plan /
    rotate_output: as gather_qmm_sorted_jt."""
    M, Kin = x.shape; E, N, W = Pg["packed"].shape; NO = int(Pg["n_out"])
    idx = _pad_idx(idx_sorted)
    if not JK.nax_available():
        g = gather_qmm_sorted_jt_steel(x, Pg, idx).astype(mx.float32)
        u = gather_qmm_sorted_jt_steel(x, Pu, idx).astype(mx.float32)
        if NO > 0:
            xo_f = xo.astype(mx.float32)[:, None, :]
            g = g + mx.gather_mm(xo_f, Pg["wout"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_sorted, sorted_indices=True).squeeze(1)
            u = u + mx.gather_mm(xo_f, Pu["wout"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_sorted, sorted_indices=True).squeeze(1)
        variant = MK.check_act(act)
        out = MK.act_mlx(g, u, variant, float(limit), MK.act_param(variant, alpha)).astype(x.dtype)
        if rotate_output:
            out = JK.h32_rows(out, x.dtype)
        return out
    meta_x, gy, extra = _launch(M, N, E, plan, rotate_output)
    wog, wou = Pg["wout"], Pu["wout"]
    if wou.dtype != wog.dtype:
        wou = wou.astype(wog.dtype)
    k = _kernel_out(Pg["K"], W, NO, JK._TNAME[x.dtype], plan is not None, bool(rotate_output), _WOUT_TNAME[wog.dtype],
                    MK.check_act(act), MK.act_param(act, alpha))
    return k(inputs=[x, Pg["packed"], Pg["scale"], Pu["packed"], Pu["scale"], idx, mx.array([M, N, Kin] + meta_x, dtype=mx.int32),
                     mx.array([float(limit)], dtype=mx.float32), xo.astype(mx.float32), wog, wou] + extra,
             grid=(((N + 63) // 64) * 128, gy, 1), threadgroup=(128, 1, 1),
             output_shapes=[(M, N)], output_dtypes=[x.dtype])[0]


# ---------------------------------------------------------------------------------------------------------------
# Fused single-projection (down_proj) with PER-EXPERT OUTLIER COLUMNS IN THE NAX EPILOGUE + FP32 OUTPUT.
# 1) Runtime `n_out` (<= 16) passed via `meta`: compiles ONE kernel per K instead of 8 -> zero cold-start compile spike.
# 2) Cooperatively caches the tile's 64 x n_out outlier inputs into threadgroup SRAM (reusing dead Wg) -> 64x fewer
#    xraw DRAM loads (~3.29 ms vs 5.09 ms/layer = +55% faster down_proj on 2K prefill chunks).
# 3) Stores directly to `device float* y` (matching stock `_jt_mm`'s FP32 output into `sorted_combine`), avoiding
#    BF16 truncation of super-expert outlier activations before cross-expert weighted summation!
_EPI_SINGLE_OUT = """
    if (n_out > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup float* xo_tg = (threadgroup float*)Wg;
      const device int* oc_e = ocol + size_t(index) * n_out;
      int oc_reg[16];
      for (int j = 0; j < n_out; ++j) oc_reg[j] = oc_e[j];
      const uint lin_t = simd_group_id * 32u + simd_lane_id;
      const uint n_xo = uint(offset_next - offset) * uint(n_out);
      for (uint idx_x = lin_t; idx_x < n_xo; idx_x += 128u) {
        const int r_rel = int(idx_x / uint(n_out));
        const int j = int(idx_x - uint(r_rel) * uint(n_out));
        const int c = oc_reg[j];
        const int r_abs = offset + r_rel;
        xo_tg[r_abs * n_out + j] = (c >= 0) ? float(xraw[size_t(y_row + r_abs) * K + c]) : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_active) {
        for (short f = 0; f < decltype(Gt)::kNumFrags; ++f)
          for (short e = 0; e < decltype(Gt)::kElemsPerFrag; ++e) {
            const short2 pos = BaseNAXFrag::get_coord(e);
            const int row = tm + (f / TN) * 16 + pos.y; const int col = tn + (f % TN) * 16 + pos.x;
            if (row >= offset && row < offset_next && col < tgp_bn) {
              const size_t wb = (size_t(index) * N + y_col + col) * n_out;
              float ad = 0.0f;
              for (int j = 0; j < n_out; ++j) {
                ad = fma(xo_tg[row * n_out + j], float(wog[wb + j]), ad);
              }
              Gt.val_frags[f][e] += ad;
            }
          }
      }
    }
"""


def _impl_single_out(K, W: int, xtname: str = "float", wtname: str = "half") -> str:
    s = _impl(K, W, "silu", 0.0).replace(
        f"jt_gather_qmm_nax_K{_tag(K)}(",
        f"jt_gather_qmm_nax_sout_K{_tag(K)}(",
        1,
    )
    s = s.replace(
        f"jt_h32_radix_K{_tag(K)}", f"jt_h32_radix_K{_tag(K)}_so"
    ).replace(
        f"jt_act_K{_tag(K)}(", f"jt_act_K{_tag(K)}_so("
    )
    # Output `y` is FP32 (matching stock `_jt_mm`'s FP32 return) so super-expert outliers keep full 23-bit precision!
    y_sig = "const device uint32_t* indices, device T* y,"
    assert s.count(y_sig) == 1, "single-out y sig"
    s = s.replace(y_sig, "const device uint32_t* indices, device float* y,", 1)
    sig = "const int M, const int N, const int K, const float lim,"
    assert s.count(sig) == 1
    s = s.replace(
        sig,
        sig + f" const int n_out, const device {xtname}* xraw, const device int* ocol, const device {wtname}* wog,",
    )
    anchor = "    if (FUSED) {\n      for (short i = 0; i < decltype(Gt)::kNumFrags; i++)"
    assert s.count(anchor) == 1, "single-out epilogue anchor"
    s = s.replace(anchor, _EPI_SINGLE_OUT + anchor)
    return s


@functools.lru_cache(maxsize=None)
def _kernel_single_out(K, W: int, tname: str, expert: bool, xtname: str, wtname: str):
    header = (
        JK._mlx_headers(["steel/gemm/gemm.h", "steel/gemm/nax.h", "steel/gemm/loader.h", "quantized_nax.h"])
        + _loader(K, 12, W)
        + _impl_single_out(K, W, xtname, wtname)
    )
    no_meta_idx = 4 if expert else 3
    src = f"""
  constexpr int BK_padded = (64 + 16 / sizeof({tname}));
  threadgroup {tname} Wg[64 * BK_padded];
  threadgroup {tname} Wu[1 * BK_padded];
  jt_gather_qmm_nax_sout_K{_tag(K)}<{tname}, 2, false, {'true' if expert else 'false'}, false>(
      x, wg, sg, wg, sg, indices, y, meta[0], meta[1], meta[2], lim[0], meta[{no_meta_idx}], xraw, ocol, wog, Wg, Wu,
      threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup{_tail_args(expert, False)});
"""
    return mx.fast.metal_kernel(
        name=f"jt_qmm_nax_sout_f32_K{_tag(K)}_w{W}_{_variant(False, expert, False)}_{tname}_x{xtname}_wo{wtname}",
        input_names=["x", "wg", "sg", "indices", "meta", "lim", "xraw", "ocol", "wog"] + _tail_inputs(expert, False),
        output_names=["y"],
        header=header,
        source=src,
    )


def gather_down_sorted_jt(x_rot, x_raw, P: dict, idx_sorted, plan=None):
    """Single-pass expert-sorted JANGT projection with per-expert outlier columns fused in the NAX epilogue (fp32 out)."""
    M, Kin = x_rot.shape
    E, N, W = P["packed"].shape
    NO = int(P["n_out"])
    if NO <= 0:
        return gather_qmm_sorted_jt(x_rot, P, idx_sorted, plan=plan).astype(mx.float32)
    if not JK.nax_available():
        out = gather_qmm_sorted_jt_steel(x_rot, P, _pad_idx(idx_sorted)).astype(mx.float32)
        oc = P["ocol"][idx_sorted]
        safe_oc = mx.maximum(oc, 0)
        xo_sel = mx.take_along_axis(x_raw.astype(mx.float32), safe_oc, axis=-1) * (oc >= 0).astype(mx.float32)
        out = out + mx.gather_mm(
            xo_sel[:, None, :],
            P["wout"].astype(mx.float32).swapaxes(-1, -2),
            rhs_indices=idx_sorted,
            sorted_indices=True,
        ).squeeze(1)
        return out
    if NO > 16:
        raise ValueError(f"gather_down_sorted_jt supports n_out <= 16, got {NO}")
    idx = _pad_idx(idx_sorted)
    meta_x, gy, extra = _launch(M, N, E, plan, False)
    wo = P["wout"]
    xr_raw = x_raw if x_raw.dtype in _WOUT_TNAME else x_raw.astype(mx.float32)
    k = _kernel_single_out(
        P["K"], W, JK._TNAME[x_rot.dtype], plan is not None,
        _WOUT_TNAME[xr_raw.dtype], _WOUT_TNAME[wo.dtype],
    )
    return k(
        inputs=[
            x_rot, P["packed"], P["scale"], idx,
            mx.array([M, N, Kin] + meta_x + [NO], dtype=mx.int32),
            mx.array([0.0], dtype=mx.float32),
            xr_raw, P["ocol"].astype(mx.int32), wo,
        ] + extra,
        grid=(((N + 63) // 64) * 128, gy, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------------------------------------------
# Metal 3 non-NAX (M1-M4) tiled JANGT prefill via JK._STEEL_IMPL (simdgroup_half8x8, BM=16 BN=32 BK=32).
def _impl_steel(K, W: int) -> str:
    s = JK._STEEL_IMPL
    # Keep only tq_gather_qmm_steel; subsequent functions in JK._STEEL_IMPL reference TQBlockLoader directly.
    cut = s.find("\ntemplate <typename T, int bits>\nMETAL_FUNC void tq_gather_gate_up_steel(")
    if cut != -1:
        s = s[:cut] + "\n"
    reps = [
        ("tq_gather_qmm_steel(", f"jt_gather_qmm_steel_K{_tag(K)}("),
        ("const device uint32_t* wg, const device half* sg,", "const device uint32_t* wg, const device float* sg,"),
        ("using loader_w_t = TQBlockLoader<T, BN, BK, BK_padded, WM * WN * SIMD_SIZE, bits>;",
         f"using loader_w_t = JTBlockLoader32_K{_tag(K)}<T, BN, BK, BK_padded, WM * WN * SIMD_SIZE>;"),
        ("const int K_w = K * bytes_per_pack / pack_factor;", f"const int K_w = {W};"),
        ("auto wl = (const device uint8_t*)wg;", "auto wl = wg;"),
    ]
    for a, b in reps:
        assert s.count(a) >= 1, a
        s = s.replace(a, b, 1)
    return s


@functools.lru_cache(maxsize=None)
def _kernel_steel(K, W: int, tname: str):
    header = (
        JK._mlx_headers(["steel/gemm/gemm.h", "quantized_utils.h", "quantized.h"])
        + _loader_steel(K, 12, W)
        + _impl_steel(K, W)
    )
    src = f"""
  constexpr int BK_padded = (32 + 16 / sizeof({tname}));
  threadgroup {tname} Xs[16 * BK_padded];
  threadgroup {tname} Ws[32 * BK_padded];
  jt_gather_qmm_steel_K{_tag(K)}<{tname}, 2>(
      x, wg, sg, indices, y, meta[0], meta[1], meta[2], Xs, Ws,
      threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
    return mx.fast.metal_kernel(
        name=f"jt_qmm_steel_K{_tag(K)}_w{W}_{tname}",
        input_names=["x", "wg", "sg", "indices", "meta"],
        output_names=["y"],
        header=header,
        source=src,
    )


def gather_qmm_sorted_jt_steel(x, P: dict, idx_sorted):
    """Metal 3 non-NAX (M1-M4) tiled JANGT sorted gather matmul (BM=16 BN=32 BK=32)."""
    M, Kin = x.shape
    E, N, W = P["packed"].shape
    idx = _pad_idx(idx_sorted)
    k = _kernel_steel(P["K"], W, JK._TNAME[x.dtype])
    return k(
        inputs=[x, P["packed"], P["scale"], idx, mx.array([M, N, Kin], dtype=mx.int32)],
        grid=(((N + 31) // 32) * 64, (M + 15) // 16, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x.dtype],
    )[0]
