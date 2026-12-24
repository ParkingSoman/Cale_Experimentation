"""Local-only evaluator for a frozen candidate and a separately authored interview."""

from pathlib import Path
import argparse
from dataclasses import asdict
import secrets
from unittest.mock import patch

from common import FRIDAY, KIT, PATHWAYS, ROOT, checkpoint, digest, load, save, sha
from measure import cases, load_topia_tokenizer, parse_strict_tool_calls, provenance
from resources import admit, guard
import blind


def validate(interview):
    # Independence of the reviewer and family novelty also need human review.
    if (
        not interview.get("reviewer")
        or interview.get("unseen_families_attested") is not True
    ):
        raise ValueError("Missing independent reviewer and family attestation")
    seen = {c["q"].casefold().strip() for c in cases()}
    sessions = interview["sessions"]
    if not sessions or not any(len(s["questions"]) >= 2 for s in sessions):
        raise ValueError("Need a multi-turn interview")
    for session in sessions:
        if not session["family"].strip() or not session["questions"]:
            raise ValueError("Empty task family")
        for q in session["questions"]:
            key = q.strip().casefold()
            if not key or key in seen:
                raise ValueError("Repeated or empty interview item")
            seen.add(key)


def freeze(folder, model, interview):
    spec = load(folder / "lock.json")
    pending = load(folder / "pending_blind.json")
    if pending["spec"] != spec or pending["released"] is not False:
        raise ValueError("Missing frozen qualification")
    if any(spec.get(k) != v for k, v in {**checkpoint(model), **provenance()}.items()):
        raise ValueError("Stale checkpoint or evaluation")
    validate(interview)
    identity = dict(
        spec=spec,
        interview=digest(interview),
        evaluator=sha(ROOT / "independent.py"),
        runner=sha(PATHWAYS / "blind.py"),
        suite=sha(FRIDAY / "external.json"),
        traces=sha(folder / "traces_42.json"),
        external=sha(folder / "external.json"),
        effort="off",
        cap=blind.CAP,
        families=blind.FAMILIES,
        version=blind.RG,
    )
    sealed = folder / "independent"
    if not sealed.exists():
        sealed.mkdir()
        save(sealed / "freeze.json", dict(identity=identity, seed=secrets.randbits(32)))
    lock = load(sealed / "freeze.json")
    if identity != lock["identity"]:
        raise ValueError("Frozen interview or evaluator changed")
    return sealed, lock


def evaluate(folder, model, interview):
    sealed, lock = freeze(folder, model, interview)
    with (
        patch.object(blind, "SEALED", sealed),
        patch.object(blind, "checked_freeze", return_value=lock),
    ):
        if not (sealed / "suite.json").exists():
            blind.materialize(FRIDAY)
    suite = load(sealed / "suite.json")
    prompts = load(sealed / "prompts.json")
    if suite["prompts"] != blind.digest(prompts) or suite["freeze"] != blind.digest(
        lock
    ):
        raise ValueError("Prompt set changed")
    dest = sealed / "responses.json"
    log = load(dest) if dest.exists() else dict(suite=suite, rows=[])
    if log["suite"] != suite or (sealed / "report.json").exists():
        raise ValueError("Mismatched or completed evaluation")
    admit()
    from topia.engine.mlx_engine import MLXTopiaEngine

    engine = MLXTopiaEngine(model)
    tok = load_topia_tokenizer(KIT)
    conversations = [
        (p["domain"], [p["question"]]) for p in prompts if p["domain"] != "followup"
    ]
    if prompts[-2]["domain"] != "dialogue" or prompts[-1]["domain"] != "followup":
        raise ValueError("unexpected follow-up layout")
    conversations[-1][1].append(prompts[-1]["question"])
    conversations += [(s["family"], s["questions"]) for s in interview["sessions"]]
    i = 0
    for family, questions in conversations:
        history = []
        for q in questions:
            history.append(dict(role="user", content=q))
            ids = tok.encode_chat(history, reasoning_effort="off")
            if i == len(log["rows"]):
                guard()
                g = engine.generate(
                    ids, temperature=0, max_new_tokens=blind.CAP, stop_ids=tok.stop_ids
                )
                log["rows"].append(
                    dict(
                        family=family,
                        prompt_ids=ids,
                        tokens=g.token_ids,
                        capped=not g.stopped_by_eos,
                    )
                )
            row = log["rows"][i]
            if ids != row["prompt_ids"] or family != row["family"]:
                raise ValueError("Interview replay changed")
            parsed = parse_strict_tool_calls(row["tokens"], tok)
            row.update(reply=parsed.content.strip(), parsed=asdict(parsed))
            history.append(dict(role="assistant", content=row["reply"]))
            i += 1
            save(dest, log)
    answers = load(sealed / "answers.json")
    if suite["answers"] != blind.digest(answers) or i != len(log["rows"]):
        raise ValueError("Sealed answers or response count changed")
    datasets = blind.datasets(lock["seed"])
    scores = [
        blind.grade(row, task, datasets)
        if row["parsed"]["protocol_valid"] and not row["parsed"]["tool_calls"]
        else "protocol"
        for task, row in zip(answers, log["rows"][: len(prompts)], strict=True)
    ]
    save(
        sealed / "report.json",
        dict(
            suite=suite,
            responses=sha(dest),
            scores=scores,
            interview_start=len(prompts),
            independent_review_required=True,
            released=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("folder", "model", "interview"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.model, load(args.interview))
