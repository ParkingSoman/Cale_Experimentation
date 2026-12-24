"""Find the degradation boundary, then repair failed groups on ambitious branches."""

from surgery import select


def explore(data, base, history, grid, engine, root):
    for n in (64, 128, 192, 96, 160, 224):
        yield f"best{n}", select(data, "interaction", n, base), None
        if n == 160 and root.name == "original":
            from stage_bank import experiment

            experiment(engine, root, data)
        if n == 192:
            from tool_repair import dependency

            dependency(engine, root, {v["label"]: v for v in history})
        if n == 96:
            from tool_repair import investigate

            investigate(engine, root, {v["label"]: v for v in history})
    from allocation import offers

    variants = list(offers(data, base, root))
    yield from variants[:3]
    if root.name == "original":
        from radical import experiment as radical

        radical(engine, root, data)
    yield from variants[3:4]
    for n in (128, 64, 192):
        for mode in ("zero", "rescale", "neighbor"):
            yield f"{mode}-best{n}", select(data, "interaction", n, base), None
        yield f"global{n}", select(data, "balanced", n, base, True), None
    yield from variants[4:]
    from frontier_repair import repairs

    yield from repairs(data, base, history, engine, root)
