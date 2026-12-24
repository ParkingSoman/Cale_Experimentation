"""Read-only analysis of paired interventions. Run with --plot to render the figure."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name):
    data = json.loads((ROOT / f"L12_{name}.json").read_text())
    if (
        name.startswith(("matched", "cpu", "binding", "factorial"))
        and data.get("output_gate") != "sigmoid"
    ):
        raise ValueError("Invalid or missing DeltaNet gate in " + name)
    return data


def pairs(transfer=False):
    key = "matched_transfer" if transfer else "matched"
    normal = load(key + "_to15")
    locked = load(key + "_locked_to15")
    assert normal["source_sha"] == locked["source_sha"]
    assert normal["arms"] == locked["arms"]
    np.testing.assert_array_equal(normal["injection"], locked["injection"])
    rows = [
        normal["arms"].index(sign + str(i))
        for i in range(4)
        for sign in ("minus", "plus")
    ]

    def field(d, layer, k):
        return np.asarray(d["layers"][str(layer)][k])[rows]

    np.testing.assert_allclose(np.array(normal["injection"])[rows], 0.10, atol=1e-6)
    assert not any(field(locked, i, "swaps").any() for i in range(13, 16))
    active = sum(field(normal, i, "swaps") for i in range(13, 16)) > 0
    natural, fixed = [field(d, 15, "residual") for d in (normal, locked)]
    np.testing.assert_allclose(natural[~active], fixed[~active], atol=1e-5)
    return active, natural, fixed


def summary():
    for transfer in (False, True):
        active, a, b = pairs(transfer)
        print(
            "transfer" if transfer else "chat",
            int(active.sum()),
            "switched of",
            active.size,
            int((a[active] > b[active]).sum()),
            "amplified",
        )
        print(
            "medians over switched positions",
            np.median(a[active]),
            np.median(b[active]),
        )
        for i in range(8):
            print(
                i // 2,
                "-+"[i % 2],
                active[i].sum(),
                np.round(np.median([a[i], b[i]], axis=1), 5),
            )
    if not (ROOT / "L12_cpu_to39.json").exists():
        return
    d = load("cpu_to39")
    print("largest cache discrepancy", max(d["parity"].values()))
    print("arm, residual change L19 / L39, median KL in nats, changed top token")
    for i, k in enumerate(d["arms"]):
        med = [np.median(d["layers"][j]["residual"][i]) for j in ("19", "39")]
        print(
            k,
            *np.round([*med, np.median(d["head"]["kl"][i])], 6),
            np.count_nonzero(np.array(d["head"]["top"][i]) != d["head"]["top"][0]),
        )


def export():
    d = load("cpu_to39")
    with (ROOT / "L12_scores.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "intervention",
                "median_relative_injection",
                "median_residual_L15",
                "median_residual_L19",
                "median_residual_L39",
                "median_kl_nats",
                "top_changes_of_10",
                "median_first_expert_switch_layer_if_any",
                "prompts_with_switch",
            ]
        )
        for i, name in enumerate(d["arms"]):
            swaps = np.stack([d["layers"][str(j)]["swaps"][i] for j in range(13, 40)])
            changed = np.any(swaps > 0, axis=0)
            when = 13 + np.argmax(swaps[:, changed] > 0, axis=0)
            w.writerow(
                [
                    name,
                    np.median(d["injection"][i]),
                    *[
                        np.median(d["layers"][str(j)]["residual"][i])
                        for j in [15, 19, 39]
                    ],
                    np.median(d["head"]["kl"][i]),
                    np.count_nonzero(
                        np.array(d["head"]["top"][i]) != d["head"]["top"][0]
                    ),
                    np.median(when) if len(when) else "",
                    sum(changed),
                ]
            )


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "font.family": "DejaVu Sans",
            "text.color": "#162b38",
            "axes.labelcolor": "#375465",
            "xtick.color": "#375465",
            "ytick.color": "#375465",
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8), facecolor="#faf9f4")
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.24, top=0.71, wspace=0.28)
    fig.text(0.045, 0.90, "Where does layer 12’s signal go?", size=23, weight="bold")
    fig.text(
        0.045,
        0.83,
        "Qwen4-35B-A3B   /   Routed experts only   /   Four residual streams   /   PLE off",
        size=12,
        color="#486672",
    )
    teal, ochre = "#087e79", "#bc572e"
    for ax in axs:
        ax.set_facecolor("#faf9f4")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dcdfde", lw=0.8)
        ax.tick_params(length=0, pad=7)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax = axs[0]
    p = load("pulse_to19")["rows"]["zero"]["reads"]
    for k, label, c in [
        ("read", "All later writes recomputed", teal),
        ("direct", "Original write carried alone", ochre),
    ]:
        ax.plot(
            [int(i) for i in p],
            [np.median(v[k]) for v in p.values()],
            marker="o",
            label=label,
            c=c,
            lw=2.5,
        )
    ax.set_title("One missing write, two paths", loc="left", pad=15, weight="bold")
    ax.set_xlabel("Layer reading the residual streams", labelpad=9)
    ax.set_ylabel("Median change in reader input")
    ax.set_ylim(0, 0.61)
    ax.set_xticks(range(13, 20))
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax = axs[1]
    active, normal, frozen = pairs()
    x = np.arange(8)
    for dx, y, c, label in [
        (-0.19, normal, teal, "Normal routing"),
        (0.19, frozen, ochre, "Fixed expert set"),
    ]:
        ax.bar(x + dx, np.median(y, axis=1), 0.36, color=c, label=label)
    ax.set_title("Equal pulses, different effects", loc="left", pad=15, weight="bold")
    ax.set_ylabel("Median change after layer 15")
    ax.set_xticks(x, [f"{j}{s}" for j in range(4) for s in ("−", "+")])
    ax.set_xlabel("Stream number and pulse sign", labelpad=9)
    ax.set_ylim(0, 0.088)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    fig.text(
        0.045,
        0.091,
        "Left   •   BF16, one write removed ten positions before the prompt ends.     Right   •   FP32 replay at the last position.",
        size=10,
    )
    fig.text(
        0.045,
        0.045,
        "Both panels show relative L2 changes on ten development prompts. They measure sensitivity, not answer accuracy.",
        size=10,
    )
    fig.savefig(ROOT / "L12.png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    summary()
    if args.csv:
        export()
    if args.plot:
        plot()
