# SPDX-License-Identifier: Apache-2.0
"""Inference caches for short-context greedy drafting on Apple M5 Ultra."""
import mlx.core as mx

def prepare_correction(model, drafter):
    correction = drafter.hidden_correction
    linear = correction.gate_up_proj
    dim = drafter.cfg["hidden_size"]
    if linear.bits != 8 or dim * 2 != linear.scales.shape[-1] * linear.group_size:
        raise ValueError("Unsupported DFly2 correction layout")

    def split_projection(start, stop):
        group = linear.group_size
        weight = mx.contiguous(linear.weight[:, start // 4:stop // 4])
        scales = mx.contiguous(linear.scales[:, start // group:stop // group].astype(mx.float32))
        biases = mx.contiguous(linear.biases[:, start // group:stop // group].astype(mx.float32))
        mx.eval(weight, scales, biases)
        def project(x):
            return mx.quantized_matmul(x.astype(mx.float32), weight, scales=scales,
                                       biases=biases, group_size=group, bits=8)
        return project

    hidden_part = split_projection(0, dim)
    token_part = split_projection(dim, 2 * dim)
    chunks = []
    for start in range(0, model.args.vocab_size, 512):
        ids = mx.arange(start, min(start + 512, model.args.vocab_size), dtype=mx.int32)
        normalized = correction.embed_norm(model.model.embed_tokens(ids))
        chunk = token_part(normalized).astype(mx.float16)
        mx.eval(chunk)
        chunks.append(chunk)
    table = mx.concatenate(chunks)
    mx.eval(table)
    if not mx.all(mx.isfinite(table)).item():
        raise ValueError("DFly2 token projection exceeds float16 range")
    return hidden_part, table

def prepare_selector(head, path):
    state = mx.load(str(path))
    order = state["order"]
    mean = state["mean"]
    basis = state["basis"].astype(mx.float32)
    block = 32
    vocab = len(order)
    if vocab != head.weight.shape[0] or vocab % block:
        raise ValueError("Vocabulary projection does not match the draft head")

    def project(x):
        return mx.quantized_matmul(
            x, head.weight, scales=head.scales.astype(mx.float32),
            biases=head.biases.astype(mx.float32), transpose=True,
            group_size=head.group_size, bits=head.bits,
        )

    index = mx.contiguous(project(basis.T).T[order].astype(mx.float16))
    offset = project(mean[None, :])[0, order].astype(mx.float16)
    basis = mx.contiguous(basis.astype(mx.float16))
    mean = mean.astype(mx.float16)
    starts = mx.arange(0, vocab, block)
    lanes = mx.arange(block)
    mx.eval(index, offset, basis, mean, starts, lanes)

    def select(hidden):
        latent = (hidden.astype(mx.float16) - mean) @ basis
        approximate = (latent @ index.T + offset).reshape(-1, block)
        first = mx.argmax(approximate, axis=-1)
        remaining = mx.where(lanes == first[:, None], -float("inf"), approximate)
        second = mx.argmax(remaining, axis=-1)
        ids = order[mx.concatenate((starts + first, starts + second))]
        scores = mx.quantized_matmul(
            hidden, head.weight[ids], scales=head.scales[ids], biases=head.biases[ids],
            transpose=True, group_size=head.group_size, bits=head.bits,
        ).reshape(-1)
        # The full head picks the smallest vocabulary ID when scores are tied.
        winner = mx.min(mx.where(scores == mx.max(scores), ids, vocab))
        return winner.reshape(hidden.shape[:-1])

    return select
