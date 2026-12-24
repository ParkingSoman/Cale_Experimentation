"""Static downstream read metric. Residual shortcut proxy, not a nonlinear Jacobian."""

from pathlib import Path
import csv
import json
import torch
from safetensors import safe_open
from statistics import median

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "local_mac_lab/kit"
NAMES = ("stories", "code", "chat", "multilingual")


def gram(w):
    w = w.float()
    return (w.T @ w) / w.square().sum().clamp_min(1e-16)


def reader(f, i):
    pre = f"model.language_model.layers.{i}."

    def weight(n):
        return f.get_tensor(pre + n + ".weight").float()

    names = ["mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]
    if pre + "linear_attn.in_proj_qkv.weight" in f.keys():
        names.extend("linear_attn.in_proj_" + s for s in ("qkv", "z", "a", "b"))
    else:
        names.extend("self_attn." + s + "_proj" for s in ("q", "k", "v"))
    terms = [gram(weight(n)) for n in names]
    for tag in ("mlp", "attn"):
        # Isotropic stream injections. Sum the four stream Grams without
        # asserting that the actual gates mix streams uniformly.
        w = weight(tag + "_hyper_connection.input_mix_weight_down")
        terms.append(gram(w.reshape(-1, 4, 2048).reshape(-1, 2048)))
    return sum(terms) / len(terms)


def basis(x, r=128):
    v, u = torch.linalg.eigh(x @ x.T)
    n = min(r, int((v > v[-1] * 1e-9).sum()))
    if not n:
        raise ValueError("empty covariance")
    return torch.linalg.qr(x.T @ u[:, -n:], mode="reduced").Q


def retention(y, q, g):
    diff = y - (y @ q) @ q.T
    den = ((y @ g) * y).sum()
    return 1 - float(diff.square().sum() / y.square().sum()), 1 - float(
        ((diff @ g) * diff).sum() / den
    )


def local():
    torch.set_num_threads(3)
    rows = []
    with (
        safe_open(KIT / "qwen4_backbone_1.81B_bf16.safetensors", framework="pt") as f,
        safe_open(KIT / "snapshots_4k_bf16.safetensors", framework="pt") as s,
    ):
        # Fixed vocab stride independent of words, labels, or calibration.
        future = gram(f.get_tensor("lm_head.weight")[::64].contiguous())
        d = s.get_tensor("domain_id")
        nat = ~s.get_tensor("is_relab").bool()
        idx = torch.arange(len(d))
        assert torch.equal(d[nat].long(), torch.arange(4).repeat_interleave(512))
        for i in reversed(range(40)):
            g = future
            if i < 39:
                now = reader(f, i + 1)
                # Half adjacent, half more distant residual readers.
                g = future = 0.5 * now + 0.5 * future
            y = s.get_slice("y_smooth")[i].float()
            ev, u = torch.linalg.eigh(g)
            random = torch.randn(
                2048, 128, generator=torch.Generator().manual_seed(419 + i)
            )
            fixed = {
                "high": u[:, -128:],
                "low": u[:, :128],
                "random": torch.linalg.qr(random, mode="reduced").Q,
            }
            # Each domain has 16 sequences with 32 positions each. Split whole
            # sequences. The same eight test sequences are used by every arm.
            for fold in (0, 1):
                train = nat & ((idx // 32) % 2 == fold)
                test = nat & ~train
                for t in range(4):
                    own = y[train & (d == t)]
                    crossed = y[train & (d == (t + 1) % 4)]
                    pooled = y[train & (idx % 4 == 0)]
                    arms = {
                        **fixed,
                        "same": basis(own),
                        "other": basis(crossed),
                        "mixed": basis(pooled),
                    }
                    target = y[test & (d == t)]
                    for mode, q in arms.items():
                        a, b = retention(target, q, g)
                        rows.append(
                            dict(
                                layer=i,
                                fold=fold,
                                test=NAMES[t],
                                mode=mode,
                                rank=q.shape[1],
                                energy=a,
                                reader_retained=b,
                            )
                        )
            if i % 5 == 0:
                print("Finished through", i, flush=True)
    with (HERE / "out/readers.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for a, b in [(0, 9), (10, 14), (15, 19), (20, 25), (26, 39)]:
        section = {}
        for mode in arms:
            chunk = [r for r in rows if a <= r["layer"] <= b and r["mode"] == mode]
            section[mode] = {
                key: median(r[key] for r in chunk)
                for key in ("energy", "reader_retained", "rank")
            }
        summary[f"L{a:02}-{b:02}"] = section
        print(a, b, {k: round(v["reader_retained"], 3) for k, v in section.items()})
    (HERE / "out/readers.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    local()
