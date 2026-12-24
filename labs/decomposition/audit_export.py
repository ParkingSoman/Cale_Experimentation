"""Independent byte comparison of each exported tensor to original packed expert IDs."""

from fast_export import KEY, ROOT
from surgery import header, survivors
from runtime import save, load
from specimen import WEIGHTS, OUT
from os.path import samefile


def verify():
    keep = survivors(load(WEIGHTS / "export.json")["cut"])
    result = dict(shared=0, sliced=0, copied=0, bytes_checked=0)
    for p in sorted(WEIGHTS.glob("*.safetensors")):
        parent = ROOT / p.name
        if samefile(p, parent):
            result["shared"] += 1
            continue
        src = header(parent)
        dst = header(p)
        with parent.open("rb") as f, p.open("rb") as g:
            offset1 = int.from_bytes(f.read(8), "little") + 8
            offset2 = int.from_bytes(g.read(8), "little") + 8
            for k, v in src.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                x, y = dst[k]["data_offsets"]
                if dst[k]["dtype"] != v["dtype"]:
                    raise ValueError(k)
                g.seek(offset2 + x)
                if m := KEY.match(k):
                    ids = keep[int(m[1])]
                    width = (b - a) // 256
                    if (
                        dst[k]["shape"] != [len(ids)] + v["shape"][1:]
                        or y - x != len(ids) * width
                    ):
                        raise ValueError(k)
                    for i in ids:
                        f.seek(offset1 + a + i * width)
                        if f.read(width) != g.read(width):
                            raise ValueError((k, i))
                    result["sliced"] += 1
                else:
                    if dst[k]["shape"] != v["shape"] or y - x != b - a:
                        raise ValueError(k)
                    f.seek(offset1 + a)
                    for j in range(0, b - a, 2**20):
                        n = min(b - a - j, 2**20)
                        if f.read(n) != g.read(n):
                            raise ValueError(k)
                    result["copied"] += 1
                result["bytes_checked"] += y - x
    if result["sliced"] != 400:
        raise ValueError("unexpected slice count")
    save(OUT / "audit.json", result)
    print(result)


if __name__ == "__main__":
    verify()
