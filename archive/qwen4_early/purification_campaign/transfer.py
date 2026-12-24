"""Offline cross-domain geometry diagnostic on historical smoothed routed outputs.
Uncentered projections have no intercept. Scores measure signal energy only.
"""

from pathlib import Path
import csv
import hashlib
import json
from statistics import median
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
RANKS = (64, 128, 256)


def energies(train, test):
    eigen, U = torch.linalg.eigh(train @ train.T)
    n = min(256, int((eigen > eigen[-1] * 1e-10).sum()))
    if not n:
        raise ValueError("empty subspace")
    basis = train.T @ U[:, -n:].flip(1) / eigen[-n:].flip(0).sqrt()
    basis = torch.linalg.qr(basis, mode="reduced").Q
    if not torch.allclose(basis.T @ basis, torch.eye(n, dtype=basis.dtype), atol=2e-5):
        raise ValueError("Unstable projection")

    def ratio(y):
        power = (y @ basis).square().sum(0).cumsum(0) / y.square().sum()
        return [float(power[min(k, n) - 1]) for k in RANKS]

    return ratio(train), ratio(test), n


def run():
    torch.set_num_threads(3)
    path = HERE.parent / "local_mac_lab/kit/snapshots_4k_bf16.safetensors"
    rows = []
    with safe_open(path, framework="pt") as data:
        d = data.get_tensor("domain_id")
        nat = ~data.get_tensor("is_relab").bool()
        assert all(int(((d == i) & nat).sum()) == 512 for i in range(4))
        for i in range(40):
            y = data.get_slice("y_smooth")[i].double()
            if not y.isfinite().all():
                raise ValueError(i)
            for t in (0, 1, 2, 3):
                x = y[(d == t) & nat]
                a, b, rank = energies(x, y[(d != t) & nat])
                _, c, _ = energies(x, y[(d != t) & ~nat])
                for k, m, n, r in zip(RANKS, a, b, c, strict=True):
                    rows.append(
                        dict(
                            layer=i,
                            rank=k,
                            source=("stories", "code", "chat", "multilingual")[t],
                            source_energy=m,
                            other_domains=n,
                            relabeled_other_domains=r,
                            random_expectation=min(rank, k) / y.size(1),
                            actual_rank=min(rank, k),
                        )
                    )
            if (i + 1) % 5 == 0:
                print(i + 1, flush=True)
    out = HERE / "out"
    with (out / "transfer.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for k in RANKS:
        for a, b in [(0, 3), (4, 13), (14, 25), (26, 39)]:
            chunk = [r for r in rows if a <= r["layer"] <= b and r["rank"] == k]
            summary[f"L{a:02}-{b:02}_r{k}"] = {
                key: round(median(r[key] for r in chunk), 5)
                for key in list(rows[0])[3:]
            }
    with path.open("rb") as f:
        summary["snapshot_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "transfer.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    run()
