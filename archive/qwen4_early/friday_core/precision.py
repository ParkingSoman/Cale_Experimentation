"""Match deployment rounding inside the local research engine for export validation.
This adapter leaves the model, serialized parameters, and Topia code untouched.
"""

from contextlib import contextmanager
from unittest.mock import patch
import mlx_rcm_runtime as rt

mx, nn = rt.mx, rt.nn
FP = mx.float32


def recurrence(self, x, cache_slot=None):
    n, t, _ = x.shape
    nv, nk, dk, dv = (
        self.num_v_heads,
        self.num_k_heads,
        self.head_k_dim,
        self.head_v_dim,
    )
    logits = self.in_proj_a(x).astype(FP) + self.dt_bias
    soft = mx.where(logits > 20, logits, mx.log1p(mx.exp(mx.clip(logits, -60, 20))))
    decay = mx.exp(-mx.exp(self.A_log) * soft)
    beta = mx.sigmoid(self.in_proj_b(x).astype(FP))
    width = self.conv_kernel_size - 1
    cache = {} if cache_slot is None else cache_slot
    tail = cache.get("conv_state")
    if tail is None:
        tail = mx.zeros((n, width, self.conv_dim), dtype=FP)
    seq = mx.concatenate([tail, self.in_proj_qkv(x).astype(FP)], axis=1)
    cache["conv_state"] = seq[:, -width:]
    taps = self._conv1d_w_taps.astype(FP)
    mixed = seq[:, :t] * taps[:, 0]
    for j in range(1, width + 1):
        mixed = mixed + seq[:, j : j + t] * taps[:, j]
    q, k, v = mx.split(nn.silu(mixed), [self.key_dim, self.key_dim * 2], axis=-1)

    def heads(x):
        return mx.repeat(rt.qwen4_l2norm(x.reshape(n, t, nk, dk)), nv // nk, axis=2)

    q = heads(q) * (dk**-0.5)
    k = heads(k)
    v = v.reshape(n, t, nv, dv)
    state = cache.get("rec_state")
    if state is None:
        state = mx.zeros((n, nv, dk, dv), dtype=FP)
    outputs = []
    for i in range(t):
        state = state * decay[:, i, :, None, None]
        key = k[:, i, :, :, None]
        residual = (v[:, i] - (key * state).sum(-2)) * beta[:, i, :, None]
        state = state + key * residual[:, :, None, :]
        outputs.append((state * q[:, i, :, :, None]).sum(-2))
        if i % 64 == 63:
            mx.eval(state, outputs)
    cache["rec_state"] = state
    z = self.in_proj_z(x).reshape(n, t, nv, dv).astype(FP)
    gate = mx.sigmoid(z) if self.norm_activation == "sigmoid" else nn.silu(z)
    y = mx.stack(outputs, axis=1)
    y = (
        y
        * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + self.eps)
        * self.norm_w.astype(FP)
    ).astype(x.dtype)
    return self.out_proj((y.astype(FP) * gate).astype(x.dtype).reshape(n, t, nv * dv))


def attention(self, x, inv_freq, cache_slot=None):
    n, t, _ = x.shape
    d = self.head_dim
    q, gate = mx.split(self.q_proj(x).reshape(n, t, self.num_heads, 2 * d), 2, axis=-1)
    k = self.k_proj(x).reshape(n, t, self.num_kv_heads, d)
    v = self.v_proj(x).reshape(k.shape).transpose(0, 2, 1, 3)
    cache = {} if cache_slot is None else cache_slot
    start = cache["k"].shape[2] if "k" in cache else 0
    theta = mx.arange(start, start + t, dtype=mx.float32)[:, None] * inv_freq[None, :]
    c, s = mx.cos(theta).astype(x.dtype), mx.sin(theta).astype(x.dtype)

    def rotary(z, w):
        z = rt.qwen4_rmsnorm(z, w, eps=self.eps).transpose(0, 2, 1, 3)
        half = inv_freq.size
        a, b = z[..., :half], z[..., half : 2 * half]
        return mx.concatenate(
            [a * c - b * s, b * c + a * s, z[..., 2 * half :]], axis=-1
        )

    q, k = rotary(q, self.q_norm_w), rotary(k, self.k_norm_w)
    if start:
        k = mx.concatenate([cache["k"], k], axis=2)
        v = mx.concatenate([cache["v"], v], axis=2)
    cache.update(k=k, v=v)
    y = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=self.scaling, mask="causal" if t > 1 else None
    )
    return self.o_proj((y.transpose(0, 2, 1, 3) * mx.sigmoid(gate)).reshape(n, t, -1))


def shared(self, x):
    y = self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
    return y if self.gate_w is None else y * mx.sigmoid(self.gate_w(x))


@contextmanager
def deployment_precision():
    with (
        patch.object(rt.MlxGatedDeltaNet, "__call__", recurrence),
        patch.object(rt.MlxFullAttention, "__call__", attention),
        patch.object(rt.MlxSharedExpert, "__call__", shared),
    ):
        yield
