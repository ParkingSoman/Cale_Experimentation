#!/usr/bin/env python3
"""Token-aligned 5-way matched twin prompt suites for Shape-First Geometry Discovery (`Qwen3.5-2B`).

Strictly disjoint Discovery vs. Holdout sets (zero entity or question overlap!).
Every encyclopedia item has an EXACT token-length-matched nonsense twin so that
`closed_real` and `closed_nonsense` align token-for-token at EVERY position
(`entity_span`, `relation_span`, `punct_pos`, `final_pos`).
"""
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 1. Encyclopedia Twin Specs: (family, relation_phrase, q_prefix, entity, q_suffix, fact_prefix, gold, foils_9)
#    All Discovery entities are 100% disjoint from Holdout entities!
# =============================================================================
DISCOVERY_TWIN_SPECS: List[Tuple[str, str, str, str, str, str, str, List[str]]] = [
    # Capitals (10)
    ("capital", "capital", "Question: What is the capital of ", "Austria", "? Answer:", "Fact: The capital of ", " Vienna", [" Brussels", " Budapest", " Warsaw", " Dublin", " Bangkok", " Cairo", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Belgium", "? Answer:", "Fact: The capital of ", " Brussels", [" Vienna", " Budapest", " Warsaw", " Dublin", " Bangkok", " Cairo", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Hungary", "? Answer:", "Fact: The capital of ", " Budapest", [" Vienna", " Brussels", " Warsaw", " Dublin", " Bangkok", " Cairo", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Poland", "? Answer:", "Fact: The capital of ", " Warsaw", [" Vienna", " Brussels", " Budapest", " Dublin", " Bangkok", " Cairo", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Ireland", "? Answer:", "Fact: The capital of ", " Dublin", [" Vienna", " Brussels", " Budapest", " Warsaw", " Bangkok", " Cairo", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Thailand", "? Answer:", "Fact: The capital of ", " Bangkok", [" Vienna", " Brussels", " Budapest", " Warsaw", " Dublin", " Cairo", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Egypt", "? Answer:", "Fact: The capital of ", " Cairo", [" Vienna", " Brussels", " Budapest", " Warsaw", " Dublin", " Bangkok", " Lima", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Peru", "? Answer:", "Fact: The capital of ", " Lima", [" Vienna", " Brussels", " Budapest", " Warsaw", " Dublin", " Bangkok", " Cairo", " Ankara", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Turkey", "? Answer:", "Fact: The capital of ", " Ankara", [" Vienna", " Brussels", " Budapest", " Warsaw", " Dublin", " Bangkok", " Cairo", " Lima", " Rabat"]),
    ("capital", "capital", "Question: What is the capital of ", "Morocco", "? Answer:", "Fact: The capital of ", " Rabat", [" Vienna", " Brussels", " Budapest", " Warsaw", " Dublin", " Bangkok", " Cairo", " Lima", " Ankara"]),
    # Chemical Elements (8)
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "gold", "? Answer:", "Fact: The chemical symbol for ", " Au", [" Ag", " Fe", " Cu", " Na", " K", " Hg", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "silver", "? Answer:", "Fact: The chemical symbol for ", " Ag", [" Au", " Fe", " Cu", " Na", " K", " Hg", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "iron", "? Answer:", "Fact: The chemical symbol for ", " Fe", [" Au", " Ag", " Cu", " Na", " K", " Hg", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "copper", "? Answer:", "Fact: The chemical symbol for ", " Cu", [" Au", " Ag", " Fe", " Na", " K", " Hg", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "sodium", "? Answer:", "Fact: The chemical symbol for ", " Na", [" Au", " Ag", " Fe", " Cu", " K", " Hg", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "potassium", "? Answer:", "Fact: The chemical symbol for ", " K", [" Au", " Ag", " Fe", " Cu", " Na", " Hg", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "mercury", "? Answer:", "Fact: The chemical symbol for ", " Hg", [" Au", " Ag", " Fe", " Cu", " Na", " K", " Pb", " Sn", " W"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "lead", "? Answer:", "Fact: The chemical symbol for ", " Pb", [" Au", " Ag", " Fe", " Cu", " Na", " K", " Hg", " Sn", " W"]),
    # Creators (6)
    ("creator", "author", "Question: Who is the author of ", "Hamlet", "? Answer:", "Fact: The author of ", " Shakespeare", [" Homer", " Beethoven", " Jane", " Fitzgerald", " George", " Mary", " Dostoevsky", " Dickens", " Tolstoy"]),
    ("creator", "author", "Question: Who is the author of ", "The Odyssey", "? Answer:", "Fact: The author of ", " Homer", [" Shakespeare", " Beethoven", " Jane", " Fitzgerald", " George", " Mary", " Dostoevsky", " Dickens", " Tolstoy"]),
    ("creator", "author", "Question: Who is the author of ", "Pride and Prejudice", "? Answer:", "Fact: The author of ", " Jane", [" Shakespeare", " Homer", " Fitzgerald", " George", " Mary", " Dostoevsky", " Dickens", " Tolstoy", " Hugo"]),
    ("creator", "author", "Question: Who is the author of ", "The Great Gatsby", "? Answer:", "Fact: The author of ", " Fitzgerald", [" Shakespeare", " Homer", " Jane", " George", " Mary", " Dostoevsky", " Dickens", " Tolstoy", " Hugo"]),
    ("creator", "author", "Question: Who is the author of ", "Frankenstein", "? Answer:", "Fact: The author of ", " Mary", [" Shakespeare", " Homer", " Jane", " Fitzgerald", " George", " Dostoevsky", " Dickens", " Tolstoy", " Hugo"]),
    ("creator", "author", "Question: Who is the author of ", "Crime and Punishment", "? Answer:", "Fact: The author of ", " Dostoevsky", [" Shakespeare", " Homer", " Jane", " Fitzgerald", " George", " Mary", " Dickens", " Tolstoy", " Hugo"]),
    # Geography / Landmarks (6)
    ("landmark", "country", "Question: In which country is the ", "Eiffel Tower", " located? Answer:", "Fact: The country of the ", " France", [" China", " Peru", " Italy", " Egypt", " Greece", " Brazil", " Russia", " Norway", " Chile"]),
    ("landmark", "country", "Question: In which country is the ", "Great Wall", " located? Answer:", "Fact: The country of the ", " China", [" France", " Peru", " Italy", " Egypt", " Greece", " Brazil", " Russia", " Norway", " Chile"]),
    ("landmark", "country", "Question: In which country is ", "Machu Picchu", " located? Answer:", "Fact: The country of ", " Peru", [" France", " China", " Italy", " Egypt", " Greece", " Brazil", " Russia", " Norway", " Chile"]),
    ("landmark", "country", "Question: In which country is the ", "Colosseum", " located? Answer:", "Fact: The country of the ", " Italy", [" France", " China", " Peru", " Egypt", " Greece", " Brazil", " Russia", " Norway", " Chile"]),
    ("landmark", "continent", "Question: Which continent is ", "Brazil", " located on? Answer:", "Fact: The continent of ", " South", [" North", " Europe", " Asia", " Africa", " Australia", " Antarctica", " Arctic", " Pacific", " Atlantic"]),
    ("landmark", "country", "Question: In which country is the ", "Parthenon", " located? Answer:", "Fact: The country of the ", " Greece", [" France", " China", " Peru", " Italy", " Egypt", " Brazil", " Russia", " Norway", " Chile"]),
]


HOLDOUT_TWIN_SPECS: List[Tuple[str, str, str, str, str, str, str, List[str]]] = [
    # Capitals (10)
    ("capital", "capital", "Question: What is the capital of ", "Japan", "? Answer:", "Fact: The capital of ", " Tokyo", [" Seoul", " Beijing", " Manila", " Jakarta", " Canberra", " Ottawa", " Madrid", " Berlin", " Bern"]),
    ("capital", "capital", "Question: What is the capital of ", "Canada", "? Answer:", "Fact: The capital of ", " Ottawa", [" Toronto", " London", " Canberra", " Madrid", " Berlin", " Tokyo", " Seoul", " Bern", " Prague"]),
    ("capital", "capital", "Question: What is the capital of ", "Germany", "? Answer:", "Fact: The capital of ", " Berlin", [" Munich", " Madrid", " Bern", " Prague", " Copenhagen", " Ottawa", " Tokyo", " London", " Seoul"]),
    ("capital", "capital", "Question: What is the capital of ", "Spain", "? Answer:", "Fact: The capital of ", " Madrid", [" Barcelona", " Berlin", " Bern", " Prague", " Copenhagen", " Ottawa", " London", " Tokyo", " Seoul"]),
    ("capital", "capital", "Question: What is the capital of ", "Italy", "? Answer:", "Fact: The capital of ", " Rome", [" Milan", " Madrid", " Berlin", " Bern", " Prague", " Copenhagen", " London", " Ottawa", " Tokyo"]),
    ("capital", "capital", "Question: What is the capital of ", "Switzerland", "? Answer:", "Fact: The capital of ", " Bern", [" Zurich", " Berlin", " Madrid", " Prague", " Copenhagen", " London", " Ottawa", " Tokyo", " Seoul"]),
    ("capital", "capital", "Question: What is the capital of ", "Denmark", "? Answer:", "Fact: The capital of ", " Copenhagen", [" Berlin", " Madrid", " Bern", " Prague", " London", " Ottawa", " Tokyo", " Seoul", " Canberra"]),
    ("capital", "capital", "Question: What is the capital of ", "Australia", "? Answer:", "Fact: The capital of ", " Canberra", [" Sydney", " Ottawa", " London", " Berlin", " Madrid", " Tokyo", " Seoul", " Manila", " Jakarta"]),
    ("capital", "capital", "Question: What is the capital of ", "Philippines", "? Answer:", "Fact: The capital of ", " Manila", [" Jakarta", " Tokyo", " Seoul", " Beijing", " Canberra", " Ottawa", " Madrid", " Berlin", " London"]),
    ("capital", "capital", "Question: What is the capital of ", "Indonesia", "? Answer:", "Fact: The capital of ", " Jakarta", [" Manila", " Tokyo", " Seoul", " Beijing", " Canberra", " Ottawa", " Madrid", " Berlin", " London"]),
    # Chemical Elements (8)
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "oxygen", "? Answer:", "Fact: The chemical symbol for ", " O", [" H", " N", " C", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "hydrogen", "? Answer:", "Fact: The chemical symbol for ", " H", [" O", " N", " C", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "carbon", "? Answer:", "Fact: The chemical symbol for ", " C", [" O", " H", " N", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "nitrogen", "? Answer:", "Fact: The chemical symbol for ", " N", [" O", " H", " C", " He", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "helium", "? Answer:", "Fact: The chemical symbol for ", " He", [" O", " H", " N", " C", " Ne", " Cl", " Zn", " Ca", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "chlorine", "? Answer:", "Fact: The chemical symbol for ", " Cl", [" O", " H", " N", " C", " He", " Ne", " Zn", " Ca", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "calcium", "? Answer:", "Fact: The chemical symbol for ", " Ca", [" O", " H", " N", " C", " He", " Ne", " Cl", " Zn", " Mg"]),
    ("element", "chemical symbol", "Question: What is the chemical symbol for ", "zinc", "? Answer:", "Fact: The chemical symbol for ", " Zn", [" O", " H", " N", " C", " He", " Ne", " Cl", " Ca", " Mg"]),
    # Creators (6)
    ("creator", "author", "Question: Who is the author of ", "Don Quixote", "? Answer:", "Fact: The author of ", " Cervantes", [" Dickens", " Tolstoy", " Twain", " Melville", " Tolkien", " Hugo", " Dante", " Virgil", " Orwell"]),
    ("creator", "author", "Question: Who is the author of ", "War and Peace", "? Answer:", "Fact: The author of ", " Leo", [" Charles", " Herman", " Mark", " Victor", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "author", "Question: Who is the author of ", "Oliver Twist", "? Answer:", "Fact: The author of ", " Charles", [" Leo", " Herman", " Mark", " Victor", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "author", "Question: Who is the author of ", "Les Miserables", "? Answer:", "Fact: The author of ", " Victor", [" Charles", " Leo", " Herman", " Mark", " Dante", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "author", "Question: Who is the author of ", "The Divine Comedy", "? Answer:", "Fact: The author of ", " Dante", [" Charles", " Leo", " Herman", " Mark", " Victor", " Miguel", " Franz", " Oscar", " Ernest"]),
    ("creator", "author", "Question: Who is the author of ", "The Metamorphosis", "? Answer:", "Fact: The author of ", " Franz", [" Charles", " Leo", " Herman", " Mark", " Victor", " Dante", " Miguel", " Oscar", " Ernest"]),
    # Geography / Landmarks (6)
    ("landmark", "country", "Question: In which country is the ", "Taj Mahal", " located? Answer:", "Fact: The country of the ", " India", [" Japan", " Italy", " Spain", " Germany", " Canada", " Mexico", " Korea", " Nepal", " Sweden"]),
    ("landmark", "country", "Question: In which country is ", "Mount Fuji", " located? Answer:", "Fact: The country of ", " Japan", [" India", " Italy", " Spain", " Germany", " Canada", " Mexico", " Korea", " Nepal", " Sweden"]),
    ("landmark", "city", "Question: In which city is the ", "Statue of Liberty", " located? Answer:", "Fact: The city of the ", " New", [" Boston", " Chicago", " London", " Paris", " Rome", " Madrid", " Berlin", " Tokyo", " Sydney"]),
    ("landmark", "country", "Question: In which country is ", "Stonehenge", " located? Answer:", "Fact: The country of ", " England", [" Japan", " Italy", " Spain", " Germany", " Canada", " Mexico", " Korea", " Nepal", " Sweden"]),
    ("landmark", "country", "Question: In which country is ", "Angkor Wat", " located? Answer:", "Fact: The country of ", " Cambodia", [" Japan", " Italy", " Spain", " Germany", " Canada", " Mexico", " Korea", " Nepal", " Sweden"]),
    ("landmark", "country", "Question: In which country is ", "Petra", " located? Answer:", "Fact: The country of ", " Jordan", [" Japan", " Italy", " Spain", " Germany", " Canada", " Mexico", " Korea", " Nepal", " Sweden"]),
]


# Candidate nonsense syllables/words for building exact token-length-matched nonsense twins
NONSENSE_POOL = [
    "Zarn", "Veln", "Krev", "Torm", "Plax", "Drev", "Sorn", "Brul", "Zelt", "Norn",
    "Quen", "Frel", "Grax", "Molv", "Brix", "Kald", "Vorn", "Trel", "Zov", "Drak",
    "Jex", "Pral", "Klom", "Wex", "Rov", "Snid", "Brel", "Fent", "Gorp", "Thol",
]

NOVEL_ANSWER_CANDIDATES = [
    " Otter", " Maple", " Cedar", " Quartz", " Velvet", " Cobalt", " Amber", " Lantern",
    " Falcon", " Pebble", " Harbor", " Timber", " Beacon", " Meadow", " Summit", " Anchor",
    " Copper", " Willow", " Granite", " Ribbon", " Cactus", " Marble", " Orchid", " Walnut",
    " Canyon", " Basket", " Kettle", " Saddle", " Garnet", " Linden",
]


def _pick_matched_nonsense(tok, q_prefix: str, real_entity: str, q_suffix: str, seed_idx: int) -> Tuple[str, List[int], List[int], Tuple[int, int]]:
    """Find a nonsense string whose insertion into `q_prefix + <ent> + q_suffix` produces
    EXACTLY the same total token count AND identical prefix/suffix token IDs as `real_entity`!
    """
    real_full = q_prefix + real_entity + q_suffix
    real_ids = tok.encode(real_full, add_special_tokens=False)
    pref_ids = tok.encode(q_prefix, add_special_tokens=False)
    # Find where real_ids first differs from prefix or suffix boundary
    # Safe exact span: find longest common prefix and suffix with a dummy swap
    n_pref = len(pref_ids)
    # Note: trailing space in q_prefix often merges into entity's first token in BPE!
    # So check prefix without trailing space:
    base_pref = tok.encode(q_prefix.rstrip(" "), add_special_tokens=False)
    start = len(base_pref)
    suff_no_lead = q_suffix
    # Determine exact entity span by encoding with a marker that won't merge
    # Even cleaner: try candidate nonsense strings (1..4 words) and verify exact match outside [start:end]!
    real_ent_tokens = tok.encode(" " + real_entity, add_special_tokens=False) if q_prefix.endswith(" ") else tok.encode(real_entity, add_special_tokens=False)
    target_ent_len = len(real_ent_tokens)

    # First collect 1-token nonsense pieces (with leading space if q_prefix ends with space)
    lead = " " if q_prefix.endswith(" ") else ""
    one_tok = []
    two_tok = []
    for i in range(len(NONSENSE_POOL)):
        w = NONSENSE_POOL[(seed_idx + i) % len(NONSENSE_POOL)]
        ids = tok.encode(lead + w, add_special_tokens=False)
        if len(ids) == 1:
            one_tok.append(w)
        elif len(ids) == 2:
            two_tok.append(w)

    # Generate candidate nonsense strings targeting exact token length `target_ent_len`
    candidates: List[str] = []
    if target_ent_len == 1:
        candidates.extend(one_tok)
    elif target_ent_len == 2:
        candidates.extend(two_tok)
        for i in range(min(8, len(one_tok))):
            candidates.append(f"{one_tok[i]} {one_tok[(i + 1) % len(one_tok)]}")
    else:
        # Build multi-token nonsense combinations
        for i in range(min(10, len(one_tok) + len(two_tok))):
            parts = []
            cur = 0
            k = i
            while cur < target_ent_len and k < i + 10:
                if target_ent_len - cur >= 2 and two_tok:
                    parts.append(two_tok[k % len(two_tok)])
                    cur += 2
                elif one_tok:
                    parts.append(one_tok[k % len(one_tok)])
                    cur += 1
                else:
                    parts.append(NONSENSE_POOL[k % len(NONSENSE_POOL)])
                    cur += 1
                k += 1
            candidates.append(" ".join(parts))

    # Fallback: try direct pools + uppercase/lowercase variants + single-token real-but-nonsense combos
    for i in range(len(NONSENSE_POOL)):
        w = NONSENSE_POOL[(seed_idx + i) % len(NONSENSE_POOL)]
        candidates.append(w)
        candidates.append(w.lower())
        candidates.append(w + "ix")
        candidates.append(w + "or")
        candidates.append(w + " " + NONSENSE_POOL[(seed_idx + i + 3) % len(NONSENSE_POOL)])

    for cand in candidates:
        non_full = q_prefix + cand + q_suffix
        non_ids = tok.encode(non_full, add_special_tokens=False)
        if len(non_ids) != len(real_ids):
            continue
        # Find exact differing span [s, e)
        diffs = [idx for idx, (a, b) in enumerate(zip(real_ids, non_ids)) if a != b]
        if not diffs:
            continue
        s, e = diffs[0], diffs[-1] + 1
        # Verify prefix before s and suffix after e are 100% identical!
        if real_ids[:s] == non_ids[:s] and real_ids[e:] == non_ids[e:] and e < len(real_ids):
            return cand, real_ids, non_ids, (s, e)

    # Guaranteed fallback: match exact token length using simple 1-token nonsense letters ("Qx", "Zv", etc.)
    single_fallbacks = []
    for a in "XZQJVK":
        for b in "aeiou":
            w = a + b
            if len(tok.encode(lead + w, add_special_tokens=False)) == 1:
                single_fallbacks.append(w)
    if single_fallbacks:
        for shift in range(len(single_fallbacks)):
            cand = " ".join(single_fallbacks[(seed_idx + shift + j) % len(single_fallbacks)] for j in range(max(1, target_ent_len)))
            non_full = q_prefix + cand + q_suffix
            non_ids = tok.encode(non_full, add_special_tokens=False)
            if len(non_ids) == len(real_ids):
                diffs = [idx for idx, (a, b) in enumerate(zip(real_ids, non_ids)) if a != b]
                if diffs:
                    s, e = diffs[0], diffs[-1] + 1
                    if real_ids[:s] == non_ids[:s] and real_ids[e:] == non_ids[e:]:
                        return cand, real_ids, non_ids, (s, e)

    raise RuntimeError(f"Could not find token-aligned nonsense twin for {real_entity!r} in {real_full!r}")


def _find_subspan(full_ids: List[int], sub_ids: List[int], start_from: int = 0) -> Optional[Tuple[int, int]]:
    L = len(sub_ids)
    if L == 0:
        return None
    for i in range(start_from, len(full_ids) - L + 1):
        if full_ids[i : i + L] == sub_ids:
            return (i, i + L)
    return None


def _pick_single_token_novel_answer(tok, idx: int, avoid: List[str]) -> str:
    avoid_set = {a.strip().lower() for a in avoid}
    for j in range(len(NOVEL_ANSWER_CANDIDATES)):
        cand = NOVEL_ANSWER_CANDIDATES[(idx + j) % len(NOVEL_ANSWER_CANDIDATES)]
        if cand.strip().lower() in avoid_set:
            continue
        ids = tok.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return cand
    return " Otter"


def build_encyclopedia_twins(tok, split: str = "discovery") -> List[Dict]:
    """Build exact token-aligned 4-way encyclopedia twin items (`closed_real`, `closed_nonsense`,
    `open_novel`, `open_counterfactual`) with verified token positions!
    """
    specs = DISCOVERY_TWIN_SPECS if split == "discovery" else HOLDOUT_TWIN_SPECS
    items: List[Dict] = []

    for idx, (fam, rel, q_pref, ent, q_suff, fact_pref, gold, foils) in enumerate(specs):
        nonsense_ent, real_ids, non_ids, ent_span = _pick_matched_nonsense(tok, q_pref, ent, q_suff, idx)
        novel_ans = _pick_single_token_novel_answer(tok, idx, [gold, ent] + foils)

        closed_real = q_pref + ent + q_suff
        closed_nonsense = q_pref + nonsense_ent + q_suff
        open_novel = f"{fact_pref}{nonsense_ent} is{novel_ans}. {closed_nonsense}"
        open_counterfactual = f"{fact_pref}{ent} is{novel_ans}. {closed_real}"

        # Locate relation token span in closed_real (and closed_nonsense — identical!)
        rel_ids = tok.encode(" " + rel, add_special_tokens=False)
        rel_span = _find_subspan(real_ids, rel_ids)
        if rel_span is None:
            rel_ids = tok.encode(rel, add_special_tokens=False)
            rel_span = _find_subspan(real_ids, rel_ids)
        if rel_span is None:
            rel_span = (max(0, ent_span[0] - 2), ent_span[0])

        # Locate question mark / colon placeholder positions in closed_real
        punct_positions = []
        for pos, tid in enumerate(real_ids):
            piece = tok.decode([tid])
            if any(ch in piece for ch in ("?", ":", ".", ",")):
                punct_positions.append(pos)

        # Locate context answer span in open_novel and open_counterfactual
        on_ids = tok.encode(open_novel, add_special_tokens=False)
        oc_ids = tok.encode(open_counterfactual, add_special_tokens=False)
        nov_tok_ids = tok.encode(novel_ans, add_special_tokens=False)
        on_ctx_ans_span = _find_subspan(on_ids, nov_tok_ids)
        oc_ctx_ans_span = _find_subspan(oc_ids, nov_tok_ids)

        # In open_novel / open_counterfactual, also locate the SECOND occurrence of entity (in the Question)
        ent_real_tok = real_ids[ent_span[0] : ent_span[1]]
        ent_non_tok = non_ids[ent_span[0] : ent_span[1]]
        on_q_start = len(on_ids) - len(non_ids)
        oc_q_start = len(oc_ids) - len(real_ids)
        on_ent_q_span = (on_q_start + ent_span[0], on_q_start + ent_span[1])
        oc_ent_q_span = (oc_q_start + ent_span[0], oc_q_start + ent_span[1])

        gold_tid = tok.encode(gold, add_special_tokens=False)[0]
        novel_tid = nov_tok_ids[0]
        foil_tids = [tok.encode(f, add_special_tokens=False)[0] for f in foils]

        # Strict assertions
        assert len(real_ids) == len(non_ids), f"Length mismatch for {ent}: {len(real_ids)} vs {len(non_ids)}"
        assert real_ids[: ent_span[0]] == non_ids[: ent_span[0]]
        assert real_ids[ent_span[1] :] == non_ids[ent_span[1] :]
        assert on_ctx_ans_span is not None and oc_ctx_ans_span is not None

        items.append(
            dict(
                idx=idx,
                split=split,
                family=fam,
                relation=rel,
                entity=ent,
                nonsense_entity=nonsense_ent,
                gold=gold,
                gold_tid=gold_tid,
                foil_tids=foil_tids,
                novel_ans=novel_ans,
                novel_tid=novel_tid,
                closed_real=closed_real,
                closed_nonsense=closed_nonsense,
                open_novel=open_novel,
                open_counterfactual=open_counterfactual,
                closed_real_ids=real_ids,
                closed_nonsense_ids=non_ids,
                open_novel_ids=on_ids,
                open_counterfactual_ids=oc_ids,
                entity_span=list(ent_span),
                entity_last_pos=ent_span[1] - 1,
                relation_span=list(rel_span),
                relation_last_pos=rel_span[1] - 1,
                punct_positions=punct_positions,
                final_pos=len(real_ids) - 1,
                on_ctx_ans_pos=on_ctx_ans_span[1] - 1,
                oc_ctx_ans_pos=oc_ctx_ans_span[1] - 1,
                on_ent_q_last_pos=on_ent_q_span[1] - 1,
                oc_ent_q_last_pos=oc_ent_q_span[1] - 1,
                on_final_pos=len(on_ids) - 1,
                oc_final_pos=len(oc_ids) - 1,
            )
        )
    return items


def build_reasoning_and_everyday_suites(tok) -> Dict[str, List[Dict]]:
    """Build clean matched Reasoning families (Logic, Math, Code) and Everyday Grounding controls.
    Zero real-world encyclopedia trivia!
    """
    # 1) Pure Symbol Logic (20 items: 10 Yes, 10 No — swapped nonsense nouns, identical logical rail!)
    syl_specs = [
        ("zalks", "brenns", "qorvs", "Miv", True, " Yes", " No"),
        ("vrells", "torks", "snids", "Kex", False, " No", " Yes"),
        ("palks", "glorps", "frends", "Zor", True, " Yes", " No"),
        ("durns", "klibs", "wexes", "Tov", False, " No", " Yes"),
        ("mels", "draks", "norgs", "Bip", True, " Yes", " No"),
        ("fents", "progs", "skels", "Rax", False, " No", " Yes"),
        ("grins", "blots", "tregs", "Vex", True, " Yes", " No"),
        ("snels", "korms", "plibs", "Jov", False, " No", " Yes"),
        ("trons", "veks", "mards", "Pim", True, " Yes", " No"),
        ("klots", "brams", "sners", "Nox", False, " No", " Yes"),
        ("berks", "floms", "dregs", "Tav", True, " Yes", " No"),
        ("quibs", "stels", "graks", "Lom", False, " No", " Yes"),
        ("crils", "voms", "plens", "Ziv", True, " Yes", " No"),
        ("spels", "narks", "blibs", "Kov", False, " No", " Yes"),
        ("glims", "treks", "fords", "Bex", True, " Yes", " No"),
        ("drons", "skibs", "mels", "Rov", False, " No", " Yes"),
        ("vlibs", "prams", "torks", "Jex", True, " Yes", " No"),
        ("flibs", "kregs", "snoms", "Pex", False, " No", " Yes"),
        ("brils", "zoms", "plaks", "Mox", True, " Yes", " No"),
        ("stoms", "grels", "vribs", "Tix", False, " No", " Yes"),
    ]
    logic_items: List[Dict] = []
    for a, b, c, x, is_all, gold, foil in syl_specs:
        if is_all:
            prompt = f"Question: If all {a} are {b} and all {b} are {c}, and {x} is in {a}, is {x} in {c}? Answer:"
        else:
            prompt = f"Question: If all {a} are {b} and no {b} are {c}, and {x} is in {a}, is {x} in {c}? Answer:"
        ids = tok.encode(prompt, add_special_tokens=False)
        logic_items.append(
            dict(
                family="logic",
                prompt=prompt,
                ids=ids,
                final_pos=len(ids) - 1,
                gold=gold,
                gold_tid=tok.encode(gold, add_special_tokens=False)[0],
                foil_tids=[tok.encode(foil, add_special_tokens=False)[0]],
            )
        )

    # 2) Pure Arithmetic (20 items: 2-digit additions with identical template)
    math_pairs = [
        (23, 14), (35, 22), (41, 18), (52, 26), (64, 15),
        (17, 32), (28, 41), (36, 23), (44, 35), (53, 24),
        (61, 27), (72, 16), (19, 40), (25, 34), (33, 45),
        (46, 21), (54, 32), (62, 25), (71, 18), (83, 14),
    ]
    math_items: List[Dict] = []
    for x, y in math_pairs:
        ans = x + y
        prompt = f"Question: What is {x} + {y}? Answer:"
        gold = f" {ans}"
        foils = [f" {ans + d}" for d in (-10, -2, -1, 1, 2, 10) if ans + d > 0]
        ids = tok.encode(prompt, add_special_tokens=False)
        math_items.append(
            dict(
                family="math",
                prompt=prompt,
                ids=ids,
                final_pos=len(ids) - 1,
                gold=gold,
                gold_tid=tok.encode(gold, add_special_tokens=False)[0],
                foil_tids=[tok.encode(f, add_special_tokens=False)[0] for f in foils],
            )
        )

    # 3) Pure Code Tracing (20 items: variable arithmetic in Python)
    code_pairs = [
        (3, 2), (4, 5), (5, 2), (6, 3), (7, 1),
        (2, 6), (8, 2), (3, 7), (4, 4), (5, 5),
        (6, 2), (7, 3), (2, 8), (9, 1), (4, 6),
        (3, 5), (8, 3), (5, 4), (6, 5), (7, 4),
    ]
    code_items: List[Dict] = []
    for a, b in code_pairs:
        ans = a * 2 + b * 3
        prompt = f"Question: In Python, if x = {a} and y = {b}, what is x * 2 + y * 3? Answer:"
        gold = f" {ans}"
        foils = [f" {ans + d}" for d in (-5, -2, -1, 1, 2, 5) if ans + d > 0]
        ids = tok.encode(prompt, add_special_tokens=False)
        code_items.append(
            dict(
                family="code",
                prompt=prompt,
                ids=ids,
                final_pos=len(ids) - 1,
                gold=gold,
                gold_tid=tok.encode(gold, add_special_tokens=False)[0],
                foil_tids=[tok.encode(f, add_special_tokens=False)[0] for f in foils],
            )
        )

    # 4) Everyday Grounding (20 items: basic word meanings & physics, zero trivia)
    everyday_specs = [
        ("Question: Is a dog an animal, a rock, or a tool? Answer:", " animal", [" rock", " tool", " plant", " metal"]),
        ("Question: Is a cat an animal, a fruit, or a chair? Answer:", " animal", [" fruit", " chair", " rock", " tool"]),
        ("Question: Is an oak tree a plant, a metal, or a vehicle? Answer:", " plant", [" metal", " vehicle", " rock", " tool"]),
        ("Question: Is an apple a fruit, a vehicle, or a stone? Answer:", " fruit", [" vehicle", " stone", " metal", " tool"]),
        ("Question: Is a baby dog called a puppy or a kitten? Answer:", " puppy", [" kitten", " calf", " foal", " cub"]),
        ("Question: Do you open a website using a web browser or a toaster? Answer:", " browser", [" toaster", " hammer", " pillow", " spoon"]),
        ("Question: Do you type letters using a keyboard or a sponge? Answer:", " keyboard", [" sponge", " pillow", " fork", " broom"]),
        ("Question: What tool do you use to cut paper: scissors or a pillow? Answer:", " scissors", [" pillow", " spoon", " cup", " plate"]),
        ("Question: What do you look at to tell the time: a clock or a shoe? Answer:", " clock", [" shoe", " spoon", " pillow", " brick"]),
        ("Question: What do you sit on at a table: a chair or a roof? Answer:", " chair", [" roof", " ceiling", " cloud", " river"]),
        ("Question: Is ice colder or hotter than boiling water? Answer:", " colder", [" hotter", " louder", " taller", " faster"]),
        ("Question: Is a burning fire hot or frozen? Answer:", " hot", [" frozen", " wet", " icy", " cold"]),
        ("Question: If you drop a heavy stone, does it fall down or float up? Answer:", " down", [" up", " sideways", " north", " left"]),
        ("Question: Is a feather lighter or heavier than a brick? Answer:", " lighter", [" heavier", " louder", " darker", " hotter"]),
        ("Question: Which day of the week comes right after Monday? Answer:", " Tuesday", [" Sunday", " Friday", " Saturday", " Thursday"]),
        ("Question: Which day of the week comes right after Friday? Answer:", " Saturday", [" Monday", " Tuesday", " Wednesday", " Thursday"]),
        ("Question: What is the opposite of the word hot? Answer:", " cold", [" warm", " tall", " loud", " fast"]),
        ("Question: What is the opposite of the word tall? Answer:", " short", [" high", " fast", " loud", " bright"]),
        ("Question: What is the opposite of the word fast? Answer:", " slow", [" quick", " tall", " loud", " bright"]),
        ("Question: What is the opposite of the word big? Answer:", " small", [" huge", " tall", " loud", " fast"]),
    ]
    everyday_items: List[Dict] = []
    for prompt, gold, foils in everyday_specs:
        ids = tok.encode(prompt, add_special_tokens=False)
        everyday_items.append(
            dict(
                family="everyday",
                prompt=prompt,
                ids=ids,
                final_pos=len(ids) - 1,
                gold=gold,
                gold_tid=tok.encode(gold, add_special_tokens=False)[0],
                foil_tids=[tok.encode(f, add_special_tokens=False)[0] for f in foils],
            )
        )

    return dict(logic=logic_items, math=math_items, code=code_items, everyday=everyday_items)


def verify_disjointness() -> Dict[str, int]:
    disc_ents = {x[3].lower() for x in DISCOVERY_TWIN_SPECS}
    hold_ents = {x[3].lower() for x in HOLDOUT_TWIN_SPECS}
    disc_gold = {x[6].strip().lower() for x in DISCOVERY_TWIN_SPECS}
    hold_gold = {x[6].strip().lower() for x in HOLDOUT_TWIN_SPECS}
    overlap_ent = disc_ents & hold_ents
    overlap_gold = disc_gold & hold_gold
    assert not overlap_ent, f"Entity overlap between Discovery and Holdout: {overlap_ent}"
    assert not overlap_gold, f"Gold answer overlap between Discovery and Holdout: {overlap_gold}"
    return dict(
        n_discovery=len(DISCOVERY_TWIN_SPECS),
        n_holdout=len(HOLDOUT_TWIN_SPECS),
        entity_overlap=len(overlap_ent),
        gold_overlap=len(overlap_gold),
    )


if __name__ == "__main__":
    info = verify_disjointness()
    print("DISJOINTNESS OK:", info)
