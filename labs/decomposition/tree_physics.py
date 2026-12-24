"""Independent equal-mass, unit-length test for G1 submissions with readable dynamics."""

import tempfile
import math
import re
import sys
import json
from pathlib import Path
from gauntlet import isolated
from runtime import save, sha
from tree_run import OUT

CASES = [
    (0.2, 0, 0.2, 0),
    (-0.2, 0, -0.2, 0),
    (0.2, 0, 0, 0),
    (0, 0, 0.2, 0),
    (1, 0.5, -0.8, 0.1),
    (-1, -0.5, 0.8, -0.1),
    (1, 0.6, 1.5, 2),
    (0.3, -0.8, 1.2, -1.4),
]


def reference(a, v, b, u):
    # Solve M alpha = force using absolute angles measured from downward vertical.
    c = math.cos(a - b)
    s = math.sin(a - b)
    f1 = -19.62 * math.sin(a) - s * u * u
    f2 = -9.81 * math.sin(b) + s * v * v
    return [(f1 - c * f2) / (2 - c * c), (2 * f2 - c * f1) / (2 - c * c)]


CALLS = {
    "cycle-65536-coact": ("derivs", "const r=derivs(a,b,v,u);return [r[2],r[3]]"),
    "cycle-65536-dynamic": (
        "derivs",
        "const r=derivs({th1:a,w1:v,th2:b,w2:u});return [r.dw1,r.dw2]",
    ),
    # Give deriv a complete parameter set for the isolated math check.
    # The integration test uses the submission's actual call site unchanged.
    "global-dual": (
        "deriv",
        "const r=deriv({...P,th1:a,w1:v,th2:b,w2:u});return [r.dw1,r.dw2]",
    ),
    "global-energy": (
        "deriv",
        "const r=deriv({th1:a,w1:v,th2:b,w2:u});return [r.dw1,r.dw2]",
    ),
    "global-prune": ("deriv", "const r=deriv([a,b,v,u]);return [r[2],r[3]]"),
    "global-sibling": ("deriv", "const r=deriv([a,v,b,u]);return [r[1],r[3]]"),
    "single256": (
        "derivs",
        "const r=derivs({th1:a,w1:v,th2:b,w2:u});return [r.w1,r.w2]",
    ),
    "four384": ("derivs", "const r=derivs([a,v,b,u]);return [r[1],r[3]]"),
    "branch448": ("deriv", "const r=deriv(a,v,b,u);return [r.dw1,r.dw2]"),
    "parent": (
        "derivs",
        "const r=derivs({th1:a,w1:v,th2:b,w2:u});return [r.dw1,r.dw2]",
    ),
    "family384b": ("deriv", "const r=deriv(a,v,b,u);return [r[2],r[3]]"),
    "delete384": ("derivs", "const r=derivs(a,v,b,u,1,1,9.81,0);return [r[1],r[3]]"),
    "cut384": ("deriv", "const r=deriv([a,v,b,u]);return [r[1],r[3]]"),
    "branch384": ("physics", "th1=a;th2=b;w1=v;w2=u;physics(1);return [w1-v,w2-u]"),
}


def function(code, name):
    i = re.search(r"function\s+" + name + r"\s*\(", code).start()
    end = code.find("{", i)
    depth = 1
    while depth:
        end += 1
        depth += int(code[end] == "{") - int(code[end] == "}")
    return code[i : end + 1]


CONSTANTS = """const L1=1,L2=1,l1=1,l2=1,m1=1,m2=1,g=9.81,damp=0,zeta=0,damping=0;
const params={L1,L2,l1,l2,m1,m2,g,damp,zeta,damping,z:0};
const P=params;
const S={...params,L:1};
let th1=0, th2=0, w1=0, w2=0;
"""


EXTRAS = {"cycle-65536-dynamic": "params.L=1;\n"}


def run_js(script):
    with tempfile.TemporaryDirectory() as d:
        status, text = isolated(Path(d), ["node", "-"], script)
    if status:
        raise ValueError(text[:600])
    return json.loads(text)


def verify(f, label):
    name, call = CALLS[label]
    script = (
        CONSTANTS
        + EXTRAS.get(label, "")
        + function(f.read_text(), name)
        + "\nconsole.log(JSON.stringify("
        + json.dumps(CASES)
        + ".map(([a,v,b,u])=>{"
        + call
        + "})));"
    )
    ys = run_js(script)
    rows = []
    for x, y in zip(CASES, ys, strict=True):
        target = reference(*x)
        # JSON.stringify converts NaN and infinities to null. A non-finite
        # result is a failed state, including when the other coordinate works.
        err = math.dist(y, target) if all(v is not None for v in y) else None
        rows.append(dict(input=x, output=y, reference=target, error=err))
    valid = [r["error"] for r in rows if r["error"] is not None]
    return dict(
        file=str(f.relative_to(OUT)),
        sha=sha(f),
        cases=rows,
        exact=sum(e < 1e-5 for e in valid),
        nonfinite=len(rows) - len(valid),
        rms=math.sqrt(sum(e**2 for e in valid) / len(rows))
        if len(valid) == len(rows)
        else None,
    )


def mechanical_energy(a, v, b, u):
    # Change from the resting configuration, independent of the zero chosen.
    dx = v * math.cos(a) + u * math.cos(b)
    dy = v * math.sin(a) + u * math.sin(b)
    return (v * v + dx * dx + dy * dy) / 2 + 9.81 * (3 - 2 * math.cos(a) - math.cos(b))


def integrate(x):
    def rhs(z):
        c, d = reference(*z)
        return z[1], c, z[3], d

    h = 1 / 960
    for _ in range(240):

        def advance(y, t):
            return [a + t * b for a, b in zip(x, y, strict=True)]

        p = rhs(x)
        q = rhs(advance(p, h / 2))
        r = rhs(advance(q, h / 2))
        s = rhs(advance(r, h))
        x = advance(
            [a + 2 * b + 2 * c + d for a, b, c, d in zip(p, q, r, s, strict=True)],
            h / 6,
        )
    return x


# Adapt only the state variables and the return convention for each submission.
STEPS = {
    "cycle-65536-coact": ("energy", "energy().te", "rk4(H)", "S", []),
    "cycle-65536-dynamic": (
        "energy",
        "energy()",
        "Object.assign(state,rk4(state,H))",
        "state",
        [],
    ),
    "global-dual": ("energy", "energy().E", "rk4(H)", "P", []),
    "parent": ("energies", "energies().tot", "rk4(state,H)", "state", []),
    "single256": (
        "energy",
        "energy().total",
        "Object.assign(S,rk4(S,H))",
        "S",
        ["add"],
    ),
    "global-sibling": ("energy", "energy().tot", "rk4(H)", "S", []),
    "global-prune": (
        "energy",
        "energy().ke + energy().pe",
        "rk4()",
        "({th1,th2,w1,w2})",
        [],
    ),
    "global-energy": ("energy", "energy()", "rk4(H)", "S", []),
}


def trajectory(f, label):
    code = f.read_text()
    energy, value, call, state, helpers = STEPS[label]
    body = "\n".join(
        function(code, key) for key in [CALLS[label][0], energy, "rk4", *helpers]
    )
    script = (
        CONSTANTS
        + EXTRAS.get(label, "")
        + body
        + """
const state=S, H=1/240;
let simTime=0;
function sample([a,v,b,u]){
  th1=a; th2=b; w1=v; w2=u; simTime=0;
  Object.assign(S,{th1,w1,th2,w2,t:0});
  Object.assign(P,{th1,w1,th2,w2,t:0});
  const initial=VALUE;
  for(let i=0;i<60;i++){CALL;}
  const final=STATE;
  return [initial,[final.th1,final.w1,final.th2,final.w2]];
}
""".replace("VALUE", value)
        .replace("CALL", call)
        .replace("STATE", state)
    )
    ys = run_js(
        script
        + "\nconsole.log(JSON.stringify("
        + json.dumps([(0, 0, 0, 0), *CASES])
        + ".map(sample)));"
    )
    rest = ys[0][0]
    rows = []
    for x, (e, y) in zip(CASES, ys[1:], strict=True):
        goal = integrate(x)
        target = mechanical_energy(*x)
        observed = e - rest if None not in (e, rest) else None
        rows.append(
            dict(
                input=x,
                reference=goal,
                observed=y,
                energy_reference=target,
                energy=observed,
                energy_ok=observed is not None and abs(observed - target) < 1e-5,
                dynamics_ok=None not in y and math.dist(goal, y) < 1e-5,
            )
        )
    return dict(
        cases=rows,
        energy=sum(r["energy_ok"] for r in rows),
        trajectory=sum(r["dynamics_ok"] for r in rows),
    )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        for f in sorted((OUT / label / "seed73").glob("G1*/*/*/index.html")):
            if f.parent.name not in ("original", "work"):
                continue
            result = verify(f, label)
            if label in STEPS:
                test = trajectory(f, label)
                result["extended"] = test
                print(
                    label,
                    f.parent.name,
                    "energy",
                    test["energy"],
                    "trajectory",
                    test["trajectory"],
                )
            dest = f.parent.parent / ("physics-" + f.parent.name + ".json")
            basic = {
                k: v for k, v in result.items() if k not in ("nonfinite", "extended")
            }
            if dest.exists():
                assert json.loads(dest.read_text()) == basic, dest
            else:
                save(dest, basic)
            save(dest.with_suffix(".extended.json"), result)
            print(
                label,
                f.parent.name,
                result["exact"],
                result["rms"],
                result["nonfinite"],
            )
