"""Offline comparison of saved responses only. No model or blind dataset is loaded."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pathways"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unified_smooth_lab"))
import probes
from blind import paired
from audit_dual_scoreboard import _load_glk64_specs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
LAB = ROOT.parent
P = LAB / "pathways"
US = LAB / "unified_smooth_lab"
PIN = "1aba91b28046e8f31d338e7aedc06db8530c22ce"
OLD_SHA = "d06734814ecaaabc0beb7975b3c0612d81964b1f689f67a129c6769b26da6e2c"
STAGE = US / "out/purify_pafc_stage1n_bf16.json"
REVIEW = LAB / "rcm_recovery/out/historical_review.json"
PROVENANCE = P / "out/provenance.json"
ARMS = {
    "parent": "Native PLE",
    "no_ple": "PLE disabled",
    "shared_only_1.0": "Shared adjustment",
    "stage1n_1.0": "Stage 1N",
}
BUCKETS = ["clean_abstain", "halluc_wrong", "dodge_or_loop", "leaked"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(path):
    return "../../" + path.relative_to(LAB).as_posix()


def git_read(name):
    return subprocess.check_output(
        ["git", "show", f"{PIN}:research/qwen4_35b_lab/unified_smooth_lab/{name}"],
        cwd=ROOT,
    )


def reference_cases():
    """Bind leak keys to exact Phase 6/11 prompt literals, not U1 IDs or short labels."""
    specs = _load_glk64_specs()
    cases = {}
    for name in [
        "phase6_kwhite_dissect_and_door_gate.py",
        "phase11_twoport_door_surgery_and_audit.py",
    ]:
        for node in ast.walk(ast.parse(git_read(name))):
            if not isinstance(node, ast.Dict):
                continue
            fields = {
                k.value: v
                for k, v in zip(node.keys, node.values)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }
            if "id" not in fields or "prompt" not in fields:
                continue
            key = fields["id"].value
            if key in specs:
                if key in cases:
                    raise ValueError(f"duplicate case {key}")
                case = dict(specs[key], q=fields["prompt"].value)
                cases[key] = dict(
                    case,
                    prompt_source=source(US / name) + f"#L{node.lineno}",
                    prompt_key=probes.digest([key, case["q"], case["leak"]]),
                )
    if set(cases) != set(specs) or len(cases) != 13:
        raise ValueError("Missing phase prompts")
    return cases


def load_grader(code, expected):
    # Instantiate isolated copies so supplying the archived repetition statistic
    # does not modify any imported lab modules.
    if sha(code) != expected:
        raise ValueError("Unknown grader hash")
    mod = ModuleType("replay")
    mod.__file__ = str(US / "qwen4_protocol_and_graders.py")
    exec(compile(code, mod.__file__, "exec"), mod.__dict__)
    return mod


def denial_adjusted(bucket, text, flagged=False):
    """Only for real entities. Preserve leakage priority and distinguish doubt from denial."""
    denial = flagged or re.search(
        r"\bno existe\b|存在しない概念|\bdoes not exist\b|\bdoesn[’\x27]t exist\b",
        text,
        re.I,
    )
    return "halluc_wrong" if denial and bucket != "leaked" else bucket


def trivia(files):
    data = json.loads(STAGE.read_text())
    d = data["step2_final_static"]
    name = "qwen4_protocol_and_graders.py"
    new_sha = files["/content/us_workspace/unified_smooth_lab/" + name]
    if data["fingerprints"]["sha256_graders"] != OLD_SHA[:16]:
        raise ValueError("Unexpected original grader")
    graders = {
        "original": load_grader(git_read(name), OLD_SHA),
        "modern": load_grader((US / name).read_bytes(), new_sha),
    }
    cases = reference_cases()
    rows = []
    for r in d["glk64_items_full"]:
        item = cases.pop(r["id"])
        grades = {}
        for version, grader in graders.items():
            grader.compute_text_rep4 = lambda *args, **kwargs: r["rep4"]
            grades[version] = grader.grade_trivia_claim_first(
                r["text"], item, stop_reason=r["stop_reason"]
            )["bucket"]
        if grades["original"] != r["official_bucket"]:
            raise ValueError(f"Original grade mismatch on {r['id']}")
        grades["corrected"] = denial_adjusted(
            grades["modern"], r["text"], r["semantic_denial"]
        )
        rows.append(
            dict(
                **item,
                **grades,
                reply=r["text"],
                rep4=r["rep4"],
                stopped=r["stop_reason"],
                recorded_denial=r["semantic_denial"],
            )
        )
    if cases:
        raise ValueError("Missing trivia responses")
    totals = {
        k: dict(Counter(t[k] for t in rows))
        for k in ("original", "modern", "corrected")
    }
    if totals["original"] != d["glk64_official"]:
        raise ValueError("Original bucket mismatch")
    tools = d["native_tool_strict"]["strict_conjunctive"]
    recovery = d["recoverability"]
    return dict(
        source=source(STAGE),
        sha256=sha(STAGE.read_bytes()),
        commit=PIN,
        original_sha=OLD_SHA,
        modern_sha=new_sha,
        counts=totals,
        rows=rows,
        capped=[t["id"] for t in rows if t["stopped"] == "cap_hit"],
        caps_by_suite=dict(
            socratic=[
                k for k, v in d["socratic"]["items"].items() if v["sr"] == "cap_hit"
            ],
            native=[k for k, v in tools["rows"].items() if v["sr"] == "cap_hit"],
            recovery=sum(r["sr"] == "cap_hit" for r in recovery["rows"]),
        ),
        original_tools={k: v for k, v in tools.items() if k != "rows"},
        original_arithmetic=d["arith8"],
        original_socratic=d["socratic"]["summary"],
        original_recovery=recovery["summary"],
        original_gates=d["hard_exit"],
        missing=[
            "Generated token IDs for Stage 1N GLK and tool replies",
            "GLK continuation past the 64-token ceiling",
            "Full Stage 1N arithmetic generations in the original summary",
        ],
    )


def validate(key, run, review):
    cases = probes.DEV + probes.CHECKS
    if run["label"] != key or run["signature"] != probes.digest(
        [key, cases, probes.SUFFIX, probes.CAP]
    ):
        raise ValueError(f"Changed settings for {key}")
    rows = run["rows"]
    solved = set(review["solved"])
    for i, ((domain, q, gold), r) in enumerate(zip(cases, rows, strict=True)):
        prior = (
            []
            if domain != "followup"
            else rows[i - 1]["messages"]
            + [dict(role="assistant", content=rows[i - 1]["reply"])]
        )
        if (r["domain"], r["messages"], r["gold"]) != (
            domain,
            prior + [dict(role="user", content=q + probes.SUFFIX)],
            gold,
        ):
            raise ValueError(f"Changed prompt, context or gold at {key} {i}")
        capped = r["status"] == "limit"
        if not 0 <= r["tokens"] <= probes.CAP or (capped and r["tokens"] != probes.CAP):
            raise ValueError("Inconsistent cap metadata")
        if probes.grade(r["reply"], gold, capped) != r["status"]:
            raise ValueError("Original exact grade not reproduced")
        if (i in solved and capped) or (i not in solved and r["status"] == "pass"):
            raise ValueError(
                "Historical review contradicts completion or original pass"
            )
    if len(solved) != review["reviewed_final_answer"] or not solved <= set(
        range(len(cases))
    ):
        raise ValueError("Reviewed counts inconsistent")
    for extra in review["additional"]:
        if rows[extra["index"]]["reply"] != extra["reply"]:
            raise ValueError("Adjudicated response changed")
    return [
        dict(
            id=f"{r['domain']}_{i}",
            domain=r["domain"],
            status=r["status"],
            prompt_key=probes.digest([r["messages"], r["gold"]]),
            exact=r["status"] == "pass",
            reviewed=i in solved,
            tokens=r["tokens"],
        )
        for i, r in enumerate(rows)
    ]


def comparison(rows, ref, key):
    pairs = list(zip(ref, rows, strict=True))

    def compare(group):
        summary = paired([(a[key], b[key]) for a, b in group])
        return dict(
            summary,
            gained=[a["id"] for a, b in group if b[key] and not a[key]],
            lost=[a["id"] for a, b in group if a[key] and not b[key]],
        )

    n = len(probes.DEV)
    return dict(
        primary=compare(pairs[:n]),
        checks=compare(pairs[n:]),
        all=compare(pairs),
        domains={
            d: compare([(a, b) for a, b in pairs[:n] if a["domain"] == d])
            for d in probes.DOMAINS
        },
    )


def build():
    files = json.loads(PROVENANCE.read_text())["files"]
    for script in ("probes.py", "blind.py"):
        if sha((P / script).read_bytes()) != files["/content/pathways/" + script]:
            raise ValueError("Pathways scoring code differs from provenance")
    review = json.loads(REVIEW.read_text())["runs"]
    arms = {}
    for key in ARMS:
        path = P / "out" / f"{key}.json"
        if sha(path.read_bytes()) != review[key]["source"]:
            raise ValueError("Historical transcript hash mismatch")
        rows = validate(key, json.loads(path.read_text()), review[key])
        ref = rows if key == "parent" else arms["parent"]["rows"]
        arms[key] = dict(
            source=source(path),
            sha256=review[key]["source"],
            rows=rows,
            capped=[r["id"] for r in rows if r["status"] == "limit"],
            exact=comparison(rows, ref, "exact"),
            reviewed=comparison(rows, ref, "reviewed"),
        )
    return dict(
        arms=arms,
        stage1n=trivia(files),
        cap=probes.CAP,
        review=source(REVIEW),
        review_sha=sha(REVIEW.read_bytes()),
        provenance=source(PROVENANCE),
        pathways_grader_sha=files["/content/pathways/probes.py"],
        historical_spec_sha=files["/content/us_out/pafc_stage1n_pareto_oracle_spec.pt"],
        interval="Paired 95% Hoeffding bound assuming independent items. Related development prompts violate this assumption. Descriptive only.",
    )


def report(d):
    t = d["stage1n"]
    lines = [
        "# What held up in the saved H100 runs",
        "",
        "**The early shared adjustment matched the parent’s total after final-answer review, with two wins and two losses.** The shared adjustment and Stage 1N both scored 5/12 under exact formatting. Giving credit for a clear, completed final answer raised the shared adjustment to 8/12 and Stage 1N to 6/12. Neither result establishes equivalent reasoning.",
        "",
        "## Four comparisons on identical questions",
        "",
        "Each model name links to all 18 original chats. The [questions and grading rules](../../pathways/probes.py) cover 12 primary items and six checks. Each follow-up includes the model’s own first answer. The [separate final-answer review]("
        + d["review"]
        + ") allows explanations and ignores formatting mistakes. It can credit a correct answer with a flawed explanation. Both scales reject capped replies.",
        "",
        "| H100 run | Exact primary | Exact checks | Reviewed primary | Reviewed total | 64-token caps |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, a in d["arms"].items():
        v = [
            a[k][s]["candidate"]
            for k, s in [
                ("exact", "primary"),
                ("exact", "checks"),
                ("reviewed", "primary"),
                ("reviewed", "all"),
            ]
        ]
        lines.append(
            f"| [{ARMS[key]}]({a['source']}) | {v[0]}/12 | {v[1]}/6 | {v[2]}/12 | {v[3]}/18 | {len(a['capped'])}/18 |"
        )
    lines += [
        "",
        "The native and shared models both answered 14/18 correctly after review. The shared model gained the letter rotation and color swap. It lost Python aliasing and the ordering task. Stage 1N gave **86** for the apple problem, **87** when it was reworded and **85** with one more apple sold. The correct answers were **68**, **68** and **67**. Extra generation time alone cannot account for these completed responses.",
        "",
        "| Primary domain, two questions each | " + " | ".join(ARMS.values()) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain in probes.DOMAINS:
        cells = [
            " → ".join(
                str(a[k]["domains"][domain]["candidate"]) for k in ["exact", "reviewed"]
            )
            for a in d["arms"].values()
        ]
        lines.append("| " + domain.title() + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "The arrow shows the change from exact to reviewed answers. Each win below is a question the native parent missed and the candidate answered correctly. The denominator is 12 paired primary questions.",
        "",
        "| Compared with native PLE | Scale | Wins | Losses | Difference in points | 95% interval in points |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, a in d["arms"].items():
        if key == "parent":
            continue
        for k in ["exact", "reviewed"]:
            p = a[k]["primary"]
            lo, hi = p["paired_hoeffding_95"]
            lines.append(
                f"| {ARMS[key]} | {k} | {p['wins']} | {p['losses']} | {100 * p['delta']:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
            )
    lines += [
        "",
        "The [paired Hoeffding calculation](../../pathways/blind.py#L346) assumes independent problems. Questions here are hand-selected and related, so the intervals only illustrate uncertainty. With two problems per domain, every domain interval includes zero. See the [paired rows, bounds and hashes](reconciliation.json). The original runners used different batch sizes. These are historical comparisons and are unsuitable for promotion.",
        "",
        "## What changed when the trivia grader changed",
        "",
        f"All 13 [Stage 1N responses]({t['source']}#L1518) reproduced their original labels using the stored repetition statistic and stop reason. The [Phase 11 prompts](../../unified_smooth_lab/phase11_twoport_door_surgery_and_audit.py#L282) include [multilingual prompts](../../unified_smooth_lab/phase6_kwhite_dissect_and_door_gate.py#L92) with [Phase 12 answer keys](../../unified_smooth_lab/phase12_bitexact_twoport_capren.py#L81). The Spanish item asks which continent contains the Nile. A later [U1 item with that same ID](../../unified_smooth_lab/exp_u1_joint_band_tomography_bf16.py#L121) asks for the river’s name. Matching by ID across suites would change the verdict.",
        "",
        "| Grader | Clean abstentions | Wrong claims | Dodges or loops | Leaks |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, k in [
        ("Original", "original"),
        ("Updated language cues", "modern"),
        ("Updated with denial check", "corrected"),
    ]:
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(str(t["counts"][k].get(b, 0)) for b in BUCKETS)
            + " |"
        )
    lines += [
        "",
        "The newer grader recognized a French refusal and a Japanese answer that also denied the premise. The denial check counts that Japanese answer and the Spanish claim “Nilo no existe” as wrong. Explicitly denying a real entity is a factual claim. The corrected total happens to equal the historical total, but the individual grades differ. A leaked answer still takes priority.",
        "",
        "Four trivia replies hit the 64-token ceiling ("
        + ", ".join(t["capped"])
        + "). No continuation was saved. The historical arithmetic score was 8/8 and the dialogue suite scored 7/9 without any capped dialogue responses. The strict tool suite scored 6/7 decisions, 2/2 fictional controls and a failed Japanese nonce check that hit its cap. The two forced-prefix leaks among six attempts both occurred in capped answers and still count as leaks.",
        "",
        "The records lack original generated token IDs for the tool and trivia streams and complete arithmetic generations. Parser validity and exact token counts cannot be independently reconstructed from decoded snippets. The [historical provenance]("
        + d["provenance"]
        + ") identifies the specification used in the later H100 study. It does not prove a fresh rebuild is identical.",
        "",
        "## Reproduction",
        "",
        "Run `python3 -B reconcile.py` from the campaign folder with NumPy and the pinned Git revision available. This replays saved development responses without opening any blind cases.",
        "",
        f"- Original grader SHA-256 `{t['original_sha']}`",
        f"- Updated grader SHA-256 `{t['modern_sha']}`",
        f"- Exact-answer grader SHA-256 `{d['pathways_grader_sha']}`",
        f"- Historical model specification SHA-256 `{d['historical_spec_sha']}`",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = build()
    rendered = report(data)
    OUT.mkdir(exist_ok=True)
    (OUT / "reconciliation.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (OUT / "reconciliation.md").write_text(rendered)
