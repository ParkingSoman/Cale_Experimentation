"""Cross-check a weight-only ranking against the archived average write Jacobian."""

import csv
import json
from statistics import median
import torch
from safetensors import safe_open
from readers import HERE, KIT, NAMES, reader, gram


def impact(y, q, j):
    removed = (y @ q) @ q.T
    transmitted = y @ j.T
    change = removed @ j.T
    energy = removed.square().sum() / y.square().sum()
    loss = change.square().sum() / transmitted.square().sum()
    return dict(
        energy=energy.item(),
        lens_change=loss.item(),
        relative_gain=(loss / energy).item(),
    )


@torch.no_grad()
def run():
    torch.set_num_threads(3)
    rows = []
    with (
        safe_open(KIT / "qwen4_backbone_1.81B_bf16.safetensors", framework="pt") as f,
        safe_open(KIT / "snapshots_4k_bf16.safetensors", framework="pt") as s,
        safe_open(KIT / "j_lens_40L.safetensors", framework="pt") as lens,
    ):
        g = gram(f.get_tensor("lm_head.weight")[::64].contiguous())
        d = s.get_tensor("domain_id")
        nat = ~s.get_tensor("is_relab").bool()
        sets = {}
        for i in reversed(range(40)):
            if i < 39:
                g = 0.5 * (reader(f, i + 1) + g)
            u = torch.linalg.eigh(g).eigenvectors
            sets[i] = {"high": u[:, -128:].clone(), "low": u[:, :128].clone()}
        for i in range(40):
            y = s.get_slice("y_smooth")[i].float()
            j = lens.get_slice("J_mlp")[i].float()
            rng = torch.Generator().manual_seed(419 + i)
            modes = {**sets[i], "wrong": sets[(i + 20) % 40]["high"]}
            for rep in range(8):
                modes[f"random{rep}"] = torch.linalg.qr(
                    torch.randn(2048, 128, generator=rng), mode="reduced"
                ).Q
            for name, q in modes.items():
                for domain in range(4):
                    rows.append(
                        dict(
                            layer=i,
                            domain=NAMES[domain],
                            mode=name,
                            **impact(y[nat & (d == domain)], q, j),
                        )
                    )
            if i % 5 == 0:
                print("Through", i, flush=True)
    with (HERE / "out/lens.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for a, b in [(0, 9), (10, 14), (15, 19), (20, 25), (26, 39)]:
        section = {}
        for mode in ["high", "low", "random", "wrong"]:
            chunk = [
                r for r in rows if a <= r["layer"] <= b and r["mode"].startswith(mode)
            ]
            section[mode] = {
                key: median(r[key] for r in chunk)
                for key in ("energy", "lens_change", "relative_gain")
            }
        summary[f"L{a:02}-{b:02}"] = section
        print(a, b, {k: round(v["relative_gain"], 3) for k, v in section.items()})
    (HERE / "out/lens.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
