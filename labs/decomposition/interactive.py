"""Run the parent, a physical checkpoint or a recorded reversible experiment."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from fast import Fast as Native, BASE
import runtime
from runtime import dialogue, load, sha
from packed import shrink


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--tools", action="store_true")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Diagnostic bounded min/max/abs/round support",
    )
    parser.add_argument("--effort", choices=["low", "off"])
    group = parser.add_mutually_exclusive_group()
    parser.add_argument("--checkpoint", type=Path)
    group.add_argument(
        "--slots",
        type=int,
        help="Cold on-demand routing with 8 to 256 expert slots per layer",
    )
    group.add_argument(
        "--bank", help="Replay a recorded causal phase schedule, e.g. stage-32-16"
    )
    group.add_argument("--trial", help="Experimental replay, e.g. original/best128")
    parser.add_argument(
        "--outside",
        type=int,
        choices=range(1, 8),
        help="Per-token nominations with --slots 48",
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=256,
        help="Limit eligible expert identities per layer with --outside",
    )
    group.add_argument(
        "--nominated", help="Replay a compact per-token experiment by label"
    )
    args = parser.parse_args()
    if args.checkpoint and any((args.trial, args.bank, args.nominated, args.outside)):
        parser.error("Use an exported model alone or with --slots")
    if args.outside and args.slots != 48:
        parser.error("--outside requires --slots 48")
    if args.pool != 256 and not args.outside:
        parser.error("--pool requires --outside")
    if not 48 <= args.pool <= 256:
        parser.error("Pool must be between 48 and 256")
    from nominated import compact
    import numpy as np

    recipe = None
    if args.nominated:
        folder = BASE / "search/original/frontier/nominated"
        if (folder / args.nominated).resolve().parent != folder.resolve():
            parser.error("Use a single trial label")
        recipe = load(folder / args.nominated / "config.json")
    if args.extended and not args.tools:
        parser.error("--extended requires --tools")
    from fast_export import reload_compact
    from tool_repair import extended

    trial = None
    if args.trial:
        folder = (BASE / "search" / args.trial).resolve()
        if folder.parent.parent != (BASE / "search").resolve():
            parser.error("Use a recorded ancestor/trial pair")
        trial = load(folder / "intervention.json")
        result = load(folder / "summary.json")
        if (
            trial["reference"] != sha(BASE / "reference/identity.json")
            or trial["cut"] != result["cut"]
            or trial.get("mode", "compact") != result.get("mode", "compact")
        ):
            parser.error("Trial identity mismatch")
        print(
            "Reversible experiment",
            args.trial,
            result["state"],
            result["projected_text"],
            "text parameters",
        )
    from demand import cold, counters
    from stage_bank import schedule

    design = None
    if args.bank:
        folder = BASE / "search/original/frontier/stages"
        if (folder / args.bank).resolve().parent != folder.resolve():
            parser.error("Use a single bank label")
        design = load(folder / args.bank / "design.json")
    if args.slots is not None:
        if not 8 <= args.slots <= 256:
            parser.error("Slots must be between 8 and 256")
        e = (
            cold(args.slots, args.checkpoint.resolve())
            if args.checkpoint
            else cold(args.slots)
        )
        if args.outside:
            from elastic import constrain

            constrain(e, args.outside, args.pool)
    else:
        e = reload_compact(args.checkpoint.resolve()) if args.checkpoint else Native()
    frozen = BASE / "reference/freeze.json"
    e.effort = args.effort or (load(frozen)["effort"] if frozen.exists() else "off")
    with (
        shrink(e, trial["cut"], trial.get("mode", "compact"))
        if trial
        else nullcontext(),
        schedule(e, design) if design else nullcontext(),
        compact(e, recipe["cut"], np.array(recipe["ranking"]), recipe["extra"])
        if recipe
        else nullcontext(),
        patch.object(runtime, "bounded", extended) if args.extended else nullcontext(),
    ):
        row = dialogue(e, dict(turns=[(args.prompt, "")], policy="free"), args.tools)
    if args.slots:
        print(e.stats(), counters(e))
    print(row["turns"][0]["calls"])
    print(row["turns"][0]["reply"])


if __name__ == "__main__":
    main()
