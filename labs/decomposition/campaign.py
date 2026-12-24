"""Gate promotion on paired task preservation and transferable tool recovery."""


def qualifying(reviews, effects, fresh=False):
    for r in reviews.values():
        if r["lost"] or r["new_failures"] or r["unrecovered"]:
            return False
        if any(
            not effects.get(k, {}).get("failed_when_unavailable")
            for k in r["possible_delegation"]
        ):
            return False
    return True


def leads_for(reviews):
    return sorted(set(k for r in reviews.values() for k in r["possible_delegation"]))


def preserve_claims(development, confirmation):
    # An internal loss only earns replacement credit on a novel problem as well.
    if not development and not confirmation:
        return True
    return bool(
        development
        and confirmation
        and all(
            v["failed_when_unavailable"]
            for v in [*development.values(), *confirmation.values()]
        )
    )


if __name__ == "__main__":
    from native_loop import main

    main()
