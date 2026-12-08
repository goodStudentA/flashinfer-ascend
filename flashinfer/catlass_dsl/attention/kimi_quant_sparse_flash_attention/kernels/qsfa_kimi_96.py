"""Three-slot, single-gather Kimi attention for 96 query heads on Ascend 950DT."""

from dataclasses import dataclass
import catlass.tla as tla
from .qsfa_kimi_empty import store_empty
from .qsfa_addr64 import (
    _clamp_row_count,
    _dm,
    _matrix_tensor,
    _matrix_tile,
    _max,
    _mode2_finish_values,
    _mode2_load_table,
    _mode2_query_bounds,
    _mode2_resolve_query,
    _mode2_tile_weights,
    _set_both_aiv,
    _signal_pipe,
    _sum,
    _vector_layout,
    _wait_both_aiv,
    declare_sync,
    init_sync,
    static_range,
    vec_init_from_sinks,
)
from .qsfa_online_pipeline import _pack_prefetched, _publish_prob, _read32


@dataclass
class Head96Buffers:
    l1_k: object
    l1_rope: object
    l1_p: object
    ub_kv0: object
    ub_kv1: object
    ub_o16: object
    ub_otmp_full: object
    ub_o: object
    ub_p: object
    ub_s: object
    ub_sum: object
    ub_max: object
    ub_dm: object
    ub_sink: object
    ub_pv_stats: object


@tla.jit
def _allocate_buffers():
    u = tla.AddressSpace.ub
    l = tla.AddressSpace.l1
    b = tla.BFloat16
    f = tla.Float32
    # Each AIV owns 48 rows. The second raw DMA bank starts after the 48 x 128 PV slice.
    return Head96Buffers(
        tla.allocate(3 * 128 * 512, b, l, 512),
        tla.allocate(2 * 128 * 64, b, l, 512),
        tla.allocate(96 * 128, b, l, 512),
        tla.allocate(32 * 672, tla.UInt8, u, 256),
        tla.allocate(17 * 576, b, u, 256),
        tla.allocate(17 * 576, b, u, 256),
        tla.allocate(6144 + 32 * 672 // 4, f, u, 256),
        tla.allocate(48 * 512, f, u, 256),
        tla.allocate(48 * 128, b, u, 256),
        tla.allocate(48 * 128, f, u, 256),
        tla.allocate(128, f, u, 256),
        tla.allocate(128, f, u, 256),
        tla.allocate(96, f, u, 256),
        tla.allocate(48, f, u, 256),
        tla.allocate(128, f, u, 256),
    )


@tla.jit
def _load_probabilities(sync, bufs, prob, prob_free):
    with tla.cube():
        tla.wait_flag(prob_free)
        _wait_both_aiv(sync.p_ready, tla.arch.MTE1)
        p = tla.make_tensor(bufs.l1_p, tla.make_layout_with_tag((96, 128), tla.BFloat16, tla.arch.zN))
        tla.copy(prob, p)
        _set_both_aiv(sync.p_free, tla.arch.MTE1)


@tla.jit
def _query_key(
    sync, bufs, query, first_q, rope_q, tmp_q, slot, rope_slot, l0b_even, l0b_odd, score, tmp_free, rope_free
):
    with tla.cube():
        dt = tla.BFloat16
        tla.wait_flag(sync.s_fix_done)
        for panel in static_range(5):
            offset = panel * 128
            width = 64 if panel == 4 else 128
            even = panel % 2 == 0
            free = sync.ab_free0 if even else sync.ab_free1
            ready = sync.ab_ready0 if even else sync.ab_ready1
            kptr = bufs.l1_rope + rope_slot * 64 * 128 if panel == 4 else bufs.l1_k + (slot * 512 + offset) * 128
            k = tla.make_tensor(kptr, tla.make_layout_with_tag((width, 128), dt, tla.arch.nZ))
            key = tla.make_tensor_like(l0b_even if even else l0b_odd, k)
            tla.wait_flag(free)
            if panel == 0:
                _wait_both_aiv(sync.kv_stage_ready, tla.arch.MTE1)
            tla.copy(key, k)
            if panel == 4:
                _set_both_aiv(rope_free, tla.arch.MTE1)
            aptr = first_q.ptr if panel == 0 else rope_q.ptr if panel == 4 else tmp_q
            a = tla.make_tensor(aptr, tla.make_layout_with_tag((96, width), dt, tla.arch.zN))
            if 0 < panel < 4:
                tla.wait_flag(tmp_free)
                tla.copy(a, _matrix_tile(query, 0, offset - 128, 96, width))
            _signal_pipe(ready)
            tla.mmad(score, a, key, init_c=panel == 0)
            tla.set_flag(free)
            if 0 < panel < 4:
                tla.set_flag(tmp_free)
        _signal_pipe(sync.s_mm_ready)
        _wait_both_aiv(sync.s_free, tla.arch.FIX)
        dst = _matrix_tensor(bufs.ub_s, 96, 128, 128, 1, tla.arch.RowMajor)
        tla.copy(dst, score, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        tla.set_flag(sync.s_fix_done)
        _set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.jit
def _probability_value(
    sync,
    bufs,
    slot,
    stats_slot,
    prob,
    l0b_even,
    l0b_odd,
    output,
    out,
    stats,
    token,
    tokens,
    first,
    last,
    prob_free,
):
    rows = 48
    for segment in static_range(4):
        # Odd PV segments borrow the score bank after softmax consumes the QK tile.
        # The QK writer and the odd PV writer use the same FIX/VECTOR credit.
        even_segment = segment % 2 == 0
        pv_scratch = bufs.ub_otmp_full if even_segment else bufs.ub_s
        with tla.cube():
            even = segment % 2 == 0
            free = sync.ab_free0 if even else sync.ab_free1
            ready = sync.ab_ready0 if even else sync.ab_ready1
            v = tla.make_tensor(
                bufs.l1_k + (slot * 512 + segment * 128) * 128,
                tla.make_layout_with_tag((128, 128), tla.BFloat16, tla.arch.zN),
            )
            value = tla.make_tensor_like(l0b_even if even else l0b_odd, v)
            acc = tla.make_tensor(
                output + segment * 96 * 128, tla.make_layout_with_tag((96, 128), tla.Float32, tla.arch.L0Clayout)
            )
            if segment == 0:
                tla.wait_flag(sync.o_fix_done0)
            tla.wait_flag(free)
            tla.copy(value, v)
            _signal_pipe(ready)
            tla.mmad(acc, prob, value, init_c=True)
            tla.set_flag(free)
            _signal_pipe(sync.o_mm_ready0)
            if tla.const_expr(even_segment):
                _wait_both_aiv(sync.o_free, tla.arch.FIX)
            else:
                if first:
                    _wait_both_aiv(sync.o_free, tla.arch.FIX)
                else:
                    _wait_both_aiv(sync.s_free, tla.arch.FIX)
            params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
            if first:
                tla.copy(_matrix_tensor(bufs.ub_o + segment * 128, 96, 128, 512, 1, tla.arch.RowMajor), acc, params)
            else:
                tla.copy(_matrix_tensor(pv_scratch, 96, 128, 128, 1, tla.arch.RowMajor), acc, params)
            if segment == 3:
                tla.set_flag(prob_free)
                tla.set_flag(sync.o_fix_done0)
                _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            _set_both_aiv(sync.o_ready, tla.arch.FIX)
        with tla.vector():
            _wait_both_aiv(sync.o_ready, tla.arch.VECTOR)
            if last:
                output_lock = sync.m_o16
                output_lock.lock(pipe=tla.arch.VECTOR)
                if first:
                    _mode2_finish_values(
                        bufs.ub_o,
                        bufs.ub_o,
                        bufs.ub_o16,
                        _dm(bufs, rows, stats_slot).ptr,
                        _sum(bufs, rows, stats_slot).ptr,
                        _max(bufs, rows, stats_slot).ptr,
                        bufs.ub_pv_stats,
                        segment,
                        128,
                        False,
                        True,
                        False,
                        rows,
                        True,
                    )
                else:
                    _mode2_finish_values(
                        bufs.ub_o,
                        pv_scratch,
                        bufs.ub_o16,
                        _dm(bufs, rows, stats_slot).ptr,
                        _sum(bufs, rows, stats_slot).ptr,
                        _max(bufs, rows, stats_slot).ptr,
                        bufs.ub_pv_stats,
                        segment,
                        128,
                        True,
                        True,
                        False,
                        rows,
                        True,
                    )
                output_lock.unlock(pipe=tla.arch.VECTOR)
                output_lock.lock(pipe=tla.arch.MTE3)
                row = token * 96 + tla.arch.sub_block_idx() * rows
                gm = _matrix_tensor(
                    out.ptr + row.to(tla.Int64) * tla.Int64(512) + segment * 128,
                    rows,
                    128,
                    512,
                    1,
                    tla.arch.RowMajor,
                )
                tla.copy(gm, _matrix_tensor(bufs.ub_o16, rows, 128, 128, 1, tla.arch.RowMajor))
                if segment == 3:
                    ld = _vector_layout(rows, 1)
                    tla.copy(tla.make_tensor(stats.ptr + row, ld), _max(bufs, rows, stats_slot))
                    tla.copy(tla.make_tensor(stats.ptr + tokens * 96 + row, ld), _sum(bufs, rows, stats_slot))
                    _signal_pipe(sync.phy_m3v)
                output_lock.unlock(pipe=tla.arch.MTE3)
            elif not first:
                _mode2_finish_values(
                    bufs.ub_o,
                    pv_scratch,
                    bufs.ub_o16,
                    _dm(bufs, rows, stats_slot).ptr,
                    _sum(bufs, rows, stats_slot).ptr,
                    _max(bufs, rows, stats_slot).ptr,
                    bufs.ub_pv_stats,
                    segment,
                    128,
                    True,
                    False,
                    False,
                    rows,
                )
            if tla.const_expr(even_segment):
                _set_both_aiv(sync.o_free, tla.arch.VECTOR)
            else:
                if first:
                    _set_both_aiv(sync.o_free, tla.arch.VECTOR)
                else:
                    _set_both_aiv(sync.s_free, tla.arch.VECTOR)


@tla.kernel
def kimi_attention_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    offsets: tla.Tensor,
    lengths: tla.Tensor,
    caps: tla.Tensor,
    out: tla.Tensor,
    stats: tla.Tensor,
    scale: tla.Float32,
    tokens: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
):
    bufs = _allocate_buffers()
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    init_sync(sync)
    dt = tla.BFloat16
    # Q columns 0:128 and the final 64 RoPE columns stay in L0A. The middle 384 stay in L1.
    q_l1 = tla.make_tensor(
        tla.allocate(96 * 384, dt, tla.AddressSpace.l1, 512), tla.make_layout_with_tag((96, 384), dt, tla.arch.zN)
    )
    first_layout = tla.make_layout_with_tag((96, 128), dt, tla.arch.zN)
    second_layout = tla.make_layout_with_tag((96, 64), dt, tla.arch.zN)
    first_q = tla.make_tensor(tla.allocate(96 * 128, dt, tla.AddressSpace.l0a, 512), first_layout)
    rope_q = tla.make_tensor(tla.allocate(96 * 64, dt, tla.AddressSpace.l0a, 512), second_layout)
    tmp_q = tla.allocate(96 * 128, dt, tla.AddressSpace.l0a, 512)
    prob = tla.make_tensor(tmp_q, first_layout)
    rope_free = tla.cross_flag("kimi_rope_free", mode=4)
    l0b_even = tla.allocate(128 * 128, dt, tla.AddressSpace.l0b, 512)
    l0b_odd = tla.allocate(128 * 128, dt, tla.AddressSpace.l0b, 512)
    score = tla.make_tensor(
        tla.allocate(96 * 128, tla.Float32, tla.AddressSpace.l0c, 1024),
        tla.make_layout_with_tag((96, 128), tla.Float32, tla.arch.L0Clayout),
    )
    output = tla.allocate(96 * 512, tla.Float32, tla.AddressSpace.l0c, 1024)
    resolved = tla.allocate(index_width, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    prob_free = tla.flag("whole_prob_free", tla.arch.CUBE, tla.arch.MTE1, id=6)
    with tla.cube():
        tla.set_flag(prob_free)
        _set_both_aiv(sync.p_free, tla.arch.MTE1)
        for _ in static_range(2):
            _set_both_aiv(rope_free, tla.arch.MTE1)
        for _ in static_range(3):
            _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
    for token in tla.range(tla.arch.block_idx(), tokens, tla.arch.block_num()):
        count = _clamp_row_count(caps[token], index_width) if has_caps else tla.as_numeric(index_width)
        if count == 0:
            store_empty(sync, bufs, out, stats, token, tokens, 96)
        else:
            seq, visible = _mode2_query_bounds(token, offsets, lengths, batch, span, table_width, causal, True)
            tiles = (count + 127) // 128
            tiles = tiles if tiles > 0 else tla.as_numeric(1)
            raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
            # The entire per-sequence page table fits here before any PV or KV prefetch starts.
            lookup = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
            with tla.vector():
                _signal_pipe(sync.bc_v2m)
            _mode2_load_table(lookup, table, seq, table_width)
            _mode2_resolve_query(
                sync,
                (raw,),
                ids,
                lookup,
                resolved,
                token * index_width,
                count if has_caps else None,
                tiles,
                visible,
                pages,
                False,
                compact=True,
            )
            gm_query = _matrix_tensor(
                q.ptr + token.to(tla.Int64) * tla.Int64(96 * 576), 96, 576, 576, 1, tla.arch.RowMajor
            )
            with tla.cube():
                tla.wait_flag(sync.q_l0a_free)
                tla.wait_flag(prob_free)
                tla.set_flag(prob_free)
                staging = q_l1.ptr
                a_stage = tla.make_tensor(staging, first_layout)
                b_stage = tla.make_tensor(staging + 96 * 128, second_layout)
                tla.copy(a_stage, _matrix_tile(gm_query, 0, 0, 96, 128))
                tla.copy(b_stage, _matrix_tile(gm_query, 0, 512, 96, 64))
                _signal_pipe(sync.q_l1_ready)
                tla.copy(first_q, a_stage)
                tla.copy(rope_q, b_stage)
                # Both resident panels have left L1 before MTE2 installs columns 128:512.
                _signal_pipe(sync.q_l0a_free)
                tla.copy(q_l1, _matrix_tile(gm_query, 0, 128, 96, 384))
                _signal_pipe(sync.q_l1_ready)
            cache = tla.Int32(4 if table_width >= 16 else 0)
            if tla.const_expr(table_width >= 16):
                # Admit small physical pools when several queries can reuse each record.
                # Mode 7 keeps the interleaved dequantizer and enables normal L2 reads.
                requested = tokens.to(tla.Int64) * tla.Int64(index_width)
                reuse_threshold = pages.to(tla.Int64) * tla.Int64(512)
                if pages <= 768 and requested >= reuse_threshold:
                    cache = tla.Int32(7)
            with tla.vector():
                start = tla.arch.sub_block_idx() * 64
                _signal_pipe(sync.bc_v2m)
                _read32(kv, resolved + start, raw, sync.m_dq_rec0, cache, False)
                _read32(
                    kv,
                    resolved + start + 32,
                    tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8),
                    sync.m_dq_rec1,
                    cache,
                    False,
                )
            vec_init_from_sinks(
                sync, bufs, stats, token, 96, 48, dt, has_sinks=0, slot_sum=1, slot_max=1, clear_o=0, omit_sink=True
            )
            # Pack n, compute QK(n-1), and consume PV(n-2). Stats ping-pong independently of the three KV slots.
            for step in tla.range(tiles + 2):
                if step < tiles:
                    mask = weights + (step % 2) * 128
                    with tla.vector():
                        _mode2_tile_weights(resolved + step * 128, mask)
                    _pack_prefetched(
                        sync,
                        bufs,
                        kv,
                        resolved + step * 128,
                        mask,
                        step % 3,
                        step + 1 < tiles,
                        cache,
                        False,
                        6144,
                        rope_ptr=bufs.l1_rope + (step % 2) * 64 * 128,
                        rope_free=rope_free,
                    )
                prev = step - 1
                if step >= 1 and step <= tiles:
                    _query_key(
                        sync,
                        bufs,
                        q_l1,
                        first_q,
                        rope_q,
                        tmp_q,
                        prev % 3,
                        prev % 2,
                        l0b_even,
                        l0b_odd,
                        score,
                        prob_free,
                        rope_free,
                    )
                if step >= 2:
                    _load_probabilities(sync, bufs, prob, prob_free)
                if step >= 1 and step <= tiles:
                    _publish_prob(sync, bufs, weights + (prev % 2) * 128, scale, prev % 2, step == tiles, True, 96)
                if step >= 2:
                    pv_tile = step - 2
                    _probability_value(
                        sync,
                        bufs,
                        pv_tile % 3,
                        pv_tile % 2,
                        prob,
                        l0b_even,
                        l0b_odd,
                        output,
                        out,
                        stats,
                        token,
                        tokens,
                        step == 2,
                        step == tiles + 1,
                        prob_free,
                    )
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
