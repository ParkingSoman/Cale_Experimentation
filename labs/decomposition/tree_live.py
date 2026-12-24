"""Online global removal. Bounds protect every competitor when costs can decrease."""

import sys
import heapq
import time
import tempfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from tree_live_basis import LIVE, ANCHOR, N, precision
from tree_live_data import Inputs
from tree_live_kernel import bounds, update
from tree_run import load, save, worker, sha, steady
from tree_cycle import STOP

WIDTH = 512
SAFETY = 0.999
PIECES = (
    "s",
    "energy",
    "res",
    "gnorm",
    "slope",
    "top",
    "values",
    "col",
    "gain",
    "orient",
)


class Bank:
    def __init__(self, ctx, e):
        self.e = e
        self.ctx = ctx
        raw, d, w = ctx.data.open(e)
        self.s = ctx.s[e]
        # The immutable sibling features can be reclaimed by the OS. One
        # unnamed file for the run, closed on exit, no persistent scratch.
        if ctx.block is None or ctx.block.size < raw.size:
            ctx.block = np.memmap(
                ctx.features, mode="r+", dtype="f", shape=(1 << 26,), offset=ctx.cursor
            )
            ctx.cursor += ctx.block.nbytes
        self.z = np.asarray(ctx.block[: raw.size]).reshape(raw.shape)
        ctx.block = ctx.block[raw.size :]
        self.z[:] = raw / self.s
        self.h = precision(self.z)
        self.rows = ctx.data.routes[e]
        self.mu = (
            np.mean(raw[512:] / w[512:, None], axis=0, dtype=float) / self.s
            if len(self.rows)
            else np.zeros(WIDTH)
        )
        scaled = (d * self.s[:, None]).astype("f")
        self.w = np.ascontiguousarray(scaled @ scaled.T)
        self.live = np.ones(WIDTH, bool)
        self.coeffs = []
        self.past = []
        self.cache = {}
        self.penalty = ctx.penalty(e)
        self.bound = bounds(self.h, self.w, self.live, self.penalty)
        self.floor = self.bound.copy()
        if ctx.stats["opened"] < 10:
            for j in (1, 71, 101, 499):
                a = ctx.data.loader.weight(e, "down_proj", j)
                assert np.array_equal(a, d[j]), (e, j)
        ctx.stats["opened"] += 1
        assert np.min(self.bound - ctx.low[e]) >= -1e-8, (
            e,
            (self.bound - ctx.low[e]).min(),
        )

    def price(self, j):
        ctx = self.ctx
        slope = ctx.slope[self.e, j]
        ident = self.e * 512 + j
        old = ctx.top[self.e, j, :4].astype("i")
        have = bool(slope and self.e >= 256)
        if have:
            p, values = ctx.topfour(self.e, j, pricing=True)
            positive = values.clip(0)
            budget = positive.max() * slope
            orient = ctx.orient[p]
            shares = positive / max(positive.sum(), 1.0e-30)
            beta = np.divide(
                shares * budget, orient, out=np.zeros(4), where=orient != 0
            )
        else:
            p = old
            beta = np.zeros(4)
        cached = self.cache.get(j)
        if (
            cached is not None
            and np.array_equal(p, cached[2])
            and np.array_equal(beta, cached[3])
        ):
            ctx.stats["reused"] += 1
            return cached
        h = self.h
        f = -h[:, j] / h[j, j]
        f[j] = 0
        if beta.any():
            # The routed target is zero off the activated rows. The inherited
            # parent may still fire there, so retain that part of the error.
            prediction = (beta / self.s[j]) @ ctx.data.history[p].astype(float)
            paid = np.r_[prediction[ANCHOR], prediction[self.rows]]
            full = prediction @ prediction + paid[:512] @ paid[:512]
            off = max(0.0, full - paid @ paid)
            t = np.einsum("ij,i->j", self.z, paid, dtype=float)
            offset = h @ t
            f -= offset - h[:, j] * (offset[j] / h[j, j])
            f[j] = 0
            err = self.z[:, j] - paid - np.einsum("ij,j->i", self.z, f, dtype=float)
            value = (off + err @ err) * self.w[j, j]
        else:
            value = (1 / h[j, j] - 0.15 * (1 + f @ f)) * self.w[j, j]
        assert value >= self.bound[j] - 1.0e-8, (ident, value, self.bound[j])
        ctx.stats["prices"] += 1
        self.cache[j] = value, f, p, beta
        if not ctx.dynamic or not have or ctx.watches[ident]["protected"]:
            self.bound[j] = value
        return self.cache[j]

    def drop(self, j, f, p, beta):
        ctx = self.ctx
        raw = ctx.data.loader.weight(self.e, "down_proj", j)
        d = raw * self.s[j]
        if self.past:
            d += np.array([v[j] for v in self.coeffs]) @ np.array(self.past)
        if len(self.past) == 0 or (len(self.past) % 50) == 0:
            diff = abs(d @ d - self.w[j, j]) / max(1.0e-12, d @ d)
            ctx.max_gram = max(ctx.max_gram, diff)
        physical = d / self.s[j]
        # Same physical write for all parents. Orientation is applied once.
        if beta.any():
            ctx.inherited[p] += beta[:, None] * physical
            ctx.add(p, beta, physical)
        macro = self.e // 256 * 768 + 512 + self.e % 256
        shift = (f @ self.mu - self.mu[j]) * self.s[j]
        if shift != 0:
            ctx.add(np.array([macro]), np.array([shift]), physical)
            ctx.stats["macro_steps"] += 1
        self.past.append(d.astype("f"))
        self.coeffs.append(f.astype("f"))
        self.bound = update(self.h, self.w, self.live, self.penalty, j, f)
        self.floor = self.bound.copy()
        self.cache.clear()


class Run:
    def __init__(self, mode, depth, limit):
        self.start = time.monotonic()
        self.dynamic = mode == "dynamic"
        self.depth = depth
        self.limit = limit
        self.name = f"{mode}-{depth}-{limit}"
        self.dest = LIVE / self.name
        self.dest.mkdir(exist_ok=True)
        self.stats = Counter()
        self.max_gram = 0.0
        self.radius = 5.0e-5 if self.dynamic else 0.0
        self.maximum = 0.0
        self.trace = []
        self.audit = []
        self.reverse = defaultdict(set)
        self.watches = {}
        self.features = tempfile.TemporaryFile(dir=LIVE)
        self.block = None
        self.cursor = 0
        self.banks = {}
        parts = defaultdict(list)
        for i in range(depth):
            file = LIVE / f"basis{i}.npz"
            assert load(LIVE / f"basis{i}.json")["sha"] == sha(file)
            with np.load(file) as f:
                for k in PIECES:
                    parts[k].append(f[k])
        for k in PIECES:
            setattr(
                self, k, np.stack(parts[k]) if k == "gain" else np.concatenate(parts[k])
            )
            del parts[k]
        self.data = Inputs(depth)
        self.orient = self.orient.astype(float)
        self.shift = np.zeros(self.col.shape, dtype=float)
        self.inherited = np.zeros(self.col.shape, dtype="f")
        self.change = np.zeros(len(self.col))
        self.versions = np.zeros(len(self.col), dtype=np.int64)
        self.low = np.empty(self.s.shape)
        self.zero = np.zeros(WIDTH)
        self.reset()
        print(
            "online",
            mode,
            depth,
            limit,
            "initialization",
            round(time.monotonic() - self.start, 2),
            flush=True,
        )

    def penalty(self, e):
        if e < 256:
            return np.zeros(WIDTH)
        peak = np.maximum(
            0,
            self.values[e, :, 0].astype(float)
            + self.gnorm[e] * (self.radius * 1.0001)
            + 2.0e-7,
        )
        return (
            np.abs(self.slope[e].astype(float))
            / self.s[e]
            * peak
            * (np.sqrt(2 * N) * 1.002)
        )

    def reset(self):
        self.queue = []
        for e in range(len(self.low)):
            if e in self.banks:
                a = self.banks[e]
                a.penalty = self.penalty(e)
                a.bound = bounds(a.h, a.w, a.live, a.penalty)
                a.floor = a.bound.copy()
                a.cache.clear()
                self.low[e] = a.bound
            else:
                self.low[e] = (
                    SAFETY
                    * self.energy[e]
                    * np.maximum(0, np.sqrt(self.res[e]) - self.penalty(e)) ** 2
                )
            self.queue.append((float(self.low[e].min()), e))
        heapq.heapify(self.queue)
        for item in self.watches.values():
            item["dirty"] = True

    def add(self, p, coeff, d):
        if not self.dynamic:
            return
        use = (coeff != 0) & (self.orient[p] != 0)
        if not use.any():
            return
        p = p[use]
        self.shift[p] += (self.orient[p] * coeff[use])[:, None] * d
        change = np.linalg.norm(self.shift[p], axis=1)
        self.change[p] = change
        self.maximum = max(self.maximum, float(change.max()))
        self.versions[p] += 1
        for key in p:
            for a in self.reverse.get(int(key), ()):
                watch = self.watches[a]
                watch["dirty"] = True
                e, j = divmod(a, 512)
                bank = self.banks[e]
                if j in bank.cache and int(key) in watch["critical"]:
                    if hasattr(bank, "floor"):
                        bank.bound[j] = bank.floor[j]
                    bank.cache.pop(j)
                    self.invalidated.add(e)

    def base_scores(self, n, reader):
        # Match the original Metal matrix operation for *all* parents, including
        # challengers. A CPU GEMV has a different reduction/operand precision.
        if not hasattr(self, "depth"):
            return self.col[:n] @ reader
        import mlx.core as mx

        if not hasattr(self, "drive"):
            self.drive = mx.array(self.col)
        a = mx.array(np.tile(reader, (128, 1)))
        return np.asarray((a @ self.drive[:n].T)[0]).astype(float)

    def topfour(self, e, j, pricing=False):
        layer = e // 256
        n = layer * 768
        ident = e * 512 + j
        idx = self.top[e, j]
        original = idx[:16].astype("i")
        if not self.dynamic:
            return original[:4], self.values[e, j, :4].astype(float)
        # Watch only descendants exposed by the lower-bound search. Unexposed
        # descendants never cache an exact cost and stay protected by the bound.
        seen = self.watches.get(ident)
        if seen is None:
            reader = self.data.loader.weight(e, "gate_proj", j) * self.gain[layer]
            seen = dict(reader=reader, dirty=True, ids=np.array([], dtype="i"))
            self.watches[ident] = seen
        reader = seen["reader"]
        g = float(self.gnorm[e, j]) * 1.0001
        # The base seventeenth score bounds every omitted parent. Price only
        # candidates whose current norm of change can bridge that gap.
        values = self.values[e, j].astype(float)
        if not seen["dirty"] and seen["last"] > values[16] + g * self.maximum + 2.0e-7:
            return seen["ids"][:4], seen["scores"][:4]
        exact = values[:16] + self.shift[original] @ reader
        audit = len(self.audit) < 60 and (
            len(self.audit) < 4 or self.stats["prices"] % 757 == 0
        )
        # During a price comparison only the first four influence the result.
        # Defer resolving entrants to slots 5..16 until an actual removal or
        # an audit. The original sixteen and the bound remain valid throughout.
        defer = pricing and not audit and hasattr(self, "depth")
        cutoff = np.partition(exact, -4)[-4] if defer else exact.min()
        threshold = values[16] + 2.0e-7
        ids = original
        base = None
        if cutoff <= threshold + g * self.maximum:
            if cutoff <= threshold:
                ids = np.arange(n, dtype="i")
                base = self.base_scores(n, reader)
                exact = base + self.shift[:n] @ reader
                self.stats["full_refresh"] += 1
            else:
                maybe = np.flatnonzero(self.change[:n] * g >= cutoff - threshold)
                maybe = np.setdiff1d(maybe, original, assume_unique=True)
                if len(maybe):
                    ids = np.r_[ids, maybe]
                    base = self.base_scores(n, reader)
                    exact = np.r_[exact, base[maybe] + self.shift[maybe] @ reader]
                    self.stats["partial_refresh"] += 1
        take = np.argsort(-exact, kind="stable")[:16]
        ids = ids[take]
        scores = exact[take]
        for p in seen.get("watched", ()):
            self.reverse[int(p)].discard(ident)
        watched = set(original.tolist()) | set(ids.tolist())
        for p in watched:
            self.reverse[int(p)].add(ident)
        # The cached price is safe until one of the critical vectors changes.
        # Include all original challengers if #5 can reach the current #4.
        protected = scores[3] > threshold + g * self.radius
        narrow = scores[3] > values[4] + 2e-7 + g * self.radius and set(ids[:4]) == set(
            original[:4]
        )
        seen.update(
            watched=watched,
            critical=set(ids[:4].tolist()) if narrow else watched,
            protected=protected,
            dirty=False,
            ids=ids,
            scores=scores,
            last=-np.inf if defer else scores[-1],
            versions=self.versions[ids].copy(),
        )
        if audit:
            # Full reconstruction using the unmodified base plus all rank-one changes.
            if base is None:
                base = self.base_scores(n, reader)
            all_scores = base + self.shift[:n] @ reader
            cpu = (self.col[:n].astype(float) + self.shift[:n]) @ reader
            rank = np.argsort(-all_scores)[:16]
            gap = float(np.max(np.abs(all_scores[rank] - scores)))
            self.audit.append(
                dict(
                    id=ident,
                    step=len(self.trace),
                    max_error=gap,
                    cpu_max_error=float(np.max(np.abs(cpu - all_scores))),
                    cpu_four=set(np.argsort(-cpu)[:4]) == set(ids[:4]),
                    same_four=set(rank[:4]) == set(ids[:4]),
                    same_sixteen=set(rank) == set(ids),
                )
            )
            assert gap < 1.0e-5, (gap, e, j, ids, rank, scores, all_scores[ids])
        return ids[:4].copy(), scores[:4].copy()

    def choose(self):
        best = np.inf
        chosen = None
        self.invalidated = set()
        seen = set()
        while self.queue and self.queue[0][0] <= best:
            bound, e = heapq.heappop(self.queue)
            if e in seen or (e in self.banks and bound != self.banks[e].bound.min()):
                continue
            if e not in self.banks:
                a = Bank(self, e)
                self.banks[e] = a
                self.low[e] = a.bound
            a = self.banks[e]
            seen.add(e)
            for j in np.argsort(a.bound, kind="stable"):
                if a.bound[j] > best:
                    break
                score, f, p, beta = a.price(int(j))
                if score < best or (score == best and (e, j) < chosen[:2]):
                    best = score
                    chosen = (e, int(j), f, p, beta)
        assert chosen is not None and np.isfinite(best)
        e, j, f, p, beta = chosen
        bank = self.banks[e]
        if self.dynamic and beta.any():
            full, _ = self.topfour(e, j)
            assert np.array_equal(p, full), (e, j, p, full)
        bank.drop(j, f, p, beta)
        key = e * 512 + j
        watch = self.watches.pop(key, None)
        if watch is not None:
            for parent in watch["watched"]:
                self.reverse[int(parent)].discard(key)
        if self.maximum > self.radius:
            self.radius = self.maximum * 1.5
            self.reset()
            self.stats["radius_refresh"] += 1
        else:
            for a in seen | self.invalidated:
                heapq.heappush(self.queue, (float(self.banks[a].bound.min()), a))
            if len(self.queue) > 2 * len(self.low):
                self.queue = list(set(self.queue))
                heapq.heapify(self.queue)
        old = self.top[e, j, :4]
        changed = not np.array_equal(np.sort(old), np.sort(p))
        if beta.any():
            self.stats["paid"] += 1
            self.stats["changed_four"] += int(changed)
            self.stats["changed_first"] += int(old[0] != p[0])
        self.trace.append((key, best, p, beta, f.astype("f")))

    def persist(self):
        records = self.trace
        seq = np.array([v[0] for v in records], dtype="i")
        assert len(seq) == len(np.unique(seq))
        dest = self.dest
        np.savez(
            dest / "steps.npz",
            seq=seq,
            cost=np.array([v[1] for v in records]),
            parent=np.array([v[2] for v in records], dtype="u2"),
            beta=np.stack([v[3] for v in records]),
            coeff=np.stack([v[4] for v in records]),
        )
        ids = np.where(np.any(self.inherited, axis=1))[0]
        np.savez(dest / "updates.npz", ids=ids, delta=self.inherited[ids])
        save(
            dest / "report.json",
            dict(
                n=len(seq),
                runtime=time.monotonic() - self.start,
                source={
                    k: sha(Path(k))
                    for k in (
                        "tree_live.py",
                        "tree_live_data.py",
                        "tree_live.cpp",
                        "tree_live_basis.py",
                        "tree_live_kernel.py",
                    )
                },
                steps=sha(dest / "steps.npz"),
                updates=sha(dest / "updates.npz"),
                max_normalized_shift=self.maximum,
                max_gram_error=self.max_gram,
                versions=int(self.versions.sum()),
                stats=dict(self.stats),
                audit=self.audit,
            ),
        )

    def run(self):
        for step in range(self.limit):
            if step % 1024 == 0 or step in (1, 10, 100):
                if time.time() >= STOP - 15:
                    break
                steady()
                print(
                    "live",
                    step,
                    round(time.monotonic() - self.start, 2),
                    self.maximum,
                    self.stats,
                    flush=True,
                )
            self.choose()
            if step + 1 in (16384, 32768, 65536):
                ids = np.where(np.any(self.inherited, axis=1))[0]
                np.savez(
                    self.dest / f"prefix-{step + 1}.npz",
                    ids=ids,
                    delta=self.inherited[ids],
                )
                if step + 1 < self.limit:
                    self.persist()
        self.persist()
        self.features.close()


if __name__ == "__main__":
    with worker():
        Run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])).run()
