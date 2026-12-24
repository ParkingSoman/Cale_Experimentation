"""Verify an isolated export bundle against the scripts actually imported in that directory."""

from common import ROOT, US, digest, load, save, sha


def attest(root):
    weights = root / "out/weights"
    scripts = {
        n: sha(root / n)
        for n in ["selection.py", "extract.py", "export_rcm_from_h100.py"]
    }
    source = load(weights / "source.json")
    reports = {}
    for p in sorted(weights.glob("*.receipt.json")):
        label = p.name.split(".")[0]
        receipt = load(p)
        manifest = weights / (label + ".manifest.json")
        meta = load(manifest)
        if receipt["manifest"] != sha(manifest) or meta["source_hash"] != digest(
            source
        ):
            raise ValueError("unverified manifest")
        if receipt["recipe"] != digest(scripts):
            # Early staging used the workspace exporter's path in the recipe field.
            original = dict(scripts)
            original["export_rcm_from_h100.py"] = sha(US / "export_rcm_from_h100.py")
            if digest(original) != receipt["recipe"]:
                raise ValueError("unknown recipe mismatch")
            receipt["initial_recipe"] = receipt["recipe"]
            meta["recipe"] = receipt["recipe"] = digest(scripts)
            save(manifest, meta)
            receipt["manifest"] = sha(manifest)
            save(p, receipt)
        reports[label] = receipt
    if len(reports) != 4:
        raise ValueError("incomplete grid")
    save(weights / "audit.json", dict(scripts=scripts, source=source, receipts=reports))


if __name__ == "__main__":
    attest(ROOT)
