from resources import guard, admit
import calibration as cal
import hashlib


def prepare():
    tok, remap, data, w, val, key = cal.build()
    src = hashlib.sha256((cal.ROOT / "base.py").read_bytes()).hexdigest()
    out = cal.ROOT / "out" / f"pafc_{key[:14]}_{src[:10]}.safetensors"
    return out, tok, remap, data, w, val, key


if __name__ == "__main__":
    admit()
    import base as b

    b.mx.set_cache_limit(256 << 20)
    out, tok, remap, data, w, val, key = prepare()
    cal.receipt(cal.ROOT / "calibration.json", data, key)

    def encode(q):
        ids = tok.encode_chat([{"role": "user", "content": q}])
        return remap.decode_sub_ids_to_orig(remap.encode_orig_ids_to_sub(ids))

    b.run_local_pafc_purification(
        out,
        [(d["domain"], d["ids"]) for d in data if not d["val"]],
        w[~val],
        encode,
        guard,
    )
