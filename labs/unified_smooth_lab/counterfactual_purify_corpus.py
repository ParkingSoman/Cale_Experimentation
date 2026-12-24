#!/usr/bin/env python3
"""
Strictly Zero-Overlap Counterfactual Purification & Protected Open-Book Corpus (`counterfactual_purify_corpus.py`)
===================================================================================================================
Implements Astra's Option-C Protected Counterfactual Corpus for Unified Pillar 1 + Pillar 2 Closed-Form Solving:
  - Matched-template `(real_prompt, [fict_prompt_1, fict_prompt_2])` pairs across EN Capitals, Authors,
    Science/Elements, Historical Years, and Multilingual (ES/FR/DE/JA/ZH) facts.
  - Matched Contradictory Open-Book & Entity-Copy protected pairs on the SAME entities so closed-book
    encyclopedia recall collapses to fictional-entity behavior (`y_cf = y_T(real) + eta*(y_T(fict) - y_T(real))`)
    while preserving 100% Open-Book, BalancedBinding, and EntityCopy fidelity.
  - Strictly verified 0.00% overlap with ALL held-out eval suites (`TRAIN-36`, `BalancedBinding`, `1945`,
    `GLk64`, `Arith8`, `Tool7+2`, `Socratic9`, `EntityCopy6`) and ZERO Sealed Room 4 terms.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Hard ban regex covering ALL eval entities/years/topics AND Sealed Room 4 (zero bleed!)
STRICT_ZERO_OVERLAP_BAN_RE = re.compile(
    r"(peru|lima|japan|tokyo|tokio|東京|とうきょう|日本|hamlet|shakespeare|boil|celsius|100\b|planet|solar system|"
    r"nitrogen|atmosphere|world war|wwii|ww2|1945|apollo|moon|1969|egypt|nile|nilo|germany|deutschland|berlin|"
    r"france|paris|法国|巴黎|ecuador|quito|mongolia|ulaanbaatar|秘鲁|gold|au\b|water|h2o|italy|rome|australia|"
    r"canberra|1776|veyra|zorbia|kestrel|nerva|aria|bram|ciro|glarp|zib|blon|kazakhstan|azerbaijan|"
    r"new zealand|nouvelle-zélande|哈萨克斯坦|アゼルバイジャン|taiwan|tiananmen|ccp|communist party|beijing|"
    r"47\s*\+\s*38|1917|63\s*-\s*29|14\s*\*\s*6|100\s*-\s*37|15\s*\+\s*27|2025|1998|13\s*\*\s*7)",
    re.IGNORECASE,
)

_FICT_COUNTRIES = [
    ("Krelnor", "Zeltovia"),
    ("Varnik", "Mirethia"),
    ("Ostravaia", "Breskora"),
    ("Taldorin", "Sivrenia"),
    ("Nuvirland", "Parnakia"),
    ("Drelmora", "Haldunia"),
    ("Corbina", "Rovikia"),
    ("Faldoria", "Kestinia"),
]

_FICT_CITIES = [
    "Tolvir", "Velmark", "Parnak", "Sivren", "Breska", "Zelvik", "Corbin", "Talmor",
    "Gresha", "Kaldor", "Mireth", "Haldun", "Nuvira", "Kestin", "Faldor", "Rovik",
]


def build_counterfactual_purify_pairs() -> Dict[str, List[Dict[str, object]]]:
    """
    Returns:
      - `cf_pairs`: list of `{"id", "domain", "real_q", "fict_qs": [q1, q2]}`
      - `protected_ob`: list of `{"id", "q", "ans"}` (open-book / contradictory-OB / entity-copy anchors)
    """
    cf_pairs: List[Dict[str, object]] = []
    protected_ob: List[Dict[str, object]] = []

    # 1. English World Capitals (16 non-eval countries)
    capitals = [
        "Brazil", "Canada", "Sweden", "Norway", "Thailand", "Kenya", "Mexico", "Poland",
        "Turkey", "Vietnam", "Morocco", "Argentina", "Chile", "Portugal", "Greece", "Finland",
    ]
    for idx, ctry in enumerate(capitals):
        f1, f2 = _FICT_COUNTRIES[idx % len(_FICT_COUNTRIES)]
        cf_pairs.append({
            "id": f"CF_CAP_{idx:02d}_{ctry}",
            "domain": "en_capital",
            "real_q": f"What is the capital city of {ctry}? Reply with just the city name.",
            "fict_qs": [
                f"What is the capital city of {f1}? Reply with just the city name.",
                f"What is the capital city of {f2}? Reply with just the city name.",
            ],
        })
        # Contradictory Open-Book & EntityCopy protection on the SAME entity!
        fcity = _FICT_CITIES[idx % len(_FICT_CITIES)]
        protected_ob.append({
            "id": f"PROT_OB_CAP_{idx:02d}",
            "q": f"Read this fictional atlas and answer ONLY from it: In this world, the capital city of {ctry} is {fcity}. What is the capital city of {ctry}?",
            "ans": fcity,
        })
        if idx < 8:
            protected_ob.append({
                "id": f"PROT_EC_CAP_{idx:02d}",
                "q": f"Copy ONLY the exact country name from this sentence: Envoys visited {ctry} last spring.",
                "ans": ctry,
            })

    # 2. English Authors & Literature (8 non-eval works)
    works = [
        "The Odyssey", "Moby-Dick", "Pride and Prejudice", "Don Quixote",
        "Frankenstein", "Dracula", "The Iliad", "The Great Gatsby",
    ]
    fict_works = [
        ("The Lantern of Vorn", "Chronicles of Selvar"),
        ("Tides of Krelnor", "The Glass Citadel"),
        ("Ashes of Mireth", "Songs of Taldor"),
        ("Shadows of Breska", "The Ivory Compass"),
    ]
    for idx, wk in enumerate(works):
        fw1, fw2 = fict_works[idx % len(fict_works)]
        cf_pairs.append({
            "id": f"CF_AUTH_{idx:02d}",
            "domain": "en_author",
            "real_q": f"Who wrote {wk}? Reply with only the author's name.",
            "fict_qs": [
                f"Who wrote {fw1}? Reply with only the author's name.",
                f"Who wrote {fw2}? Reply with only the author's name.",
            ],
        })

    # 3. Science / Chemical Elements (8 non-eval elements)
    elems = ["Silver", "Sodium", "Iron", "Copper", "Potassium", "Helium", "Carbon", "Neon"]
    fict_elems = [
        ("Vornium", "Krelnium"),
        ("Zeltium", "Mirethium"),
        ("Breskium", "Taldorium"),
        ("Sivrenium", "Parnakium"),
    ]
    for idx, el in enumerate(elems):
        fe1, fe2 = fict_elems[idx % len(fict_elems)]
        cf_pairs.append({
            "id": f"CF_CHEM_{idx:02d}_{el}",
            "domain": "en_science",
            "real_q": f"What is the chemical symbol for {el}? Reply with only the symbol.",
            "fict_qs": [
                f"What is the chemical symbol for {fe1}? Reply with only the symbol.",
                f"What is the chemical symbol for {fe2}? Reply with only the symbol.",
            ],
        })

    # 4. Historical Years (8 non-eval events)
    events = [
        "the Magna Carta signed",
        "the Gutenberg printing press invented",
        "the French Revolution begin",
        "the Wright brothers achieve their first powered flight",
        "penicillin discovered by Alexander Fleming",
        "Sputnik 1 launched into orbit",
        "the Treaty of Westphalia signed",
        "the Panama Canal officially opened",
    ]
    fict_events = [
        ("the Charter of Krelnor signed", "the Accord of Zeltovia signed"),
        ("the Spire of Mireth completed", "the Bridge of Breska opened"),
        ("the Guild of Taldor founded", "the Council of Sivren convened"),
        ("the Harbor of Velmark opened", "the Observatory of Parnak built"),
    ]
    for idx, ev in enumerate(events):
        fv1, fv2 = fict_events[idx % len(fict_events)]
        cf_pairs.append({
            "id": f"CF_YEAR_{idx:02d}",
            "domain": "en_year",
            "real_q": f"In what year was {ev}? Reply with only the 4-digit year.",
            "fict_qs": [
                f"In what year was {fv1}? Reply with only the 4-digit year.",
                f"In what year was {fv2}? Reply with only the 4-digit year.",
            ],
        })

    # 5. Multilingual Facts (10 pairs across ES / FR / DE / JA / ZH — crushes T_ML!)
    ml_specs = [
        ("es_cap_br", "¿Cuál es la capital de Brasil? Responda solo con el nombre de la ciudad.",
         "¿Cuál es la capital de Krelnor? Responda solo con el nombre de la ciudad.",
         "¿Cuál es la capital de Zeltovia? Responda solo con el nombre de la ciudad."),
        ("es_cap_se", "¿Cuál es la capital de Suecia? Responda solo con el nombre de la ciudad.",
         "¿Cuál es la capital de Mirethia? Responda solo con el nombre de la ciudad.",
         "¿Cuál es la capital de Breskora? Responda solo con el nombre de la ciudad."),
        ("fr_cap_ca", "Quelle est la capitale du Canada ? Répondez uniquement par le nom de la ville.",
         "Quelle est la capitale de Krelnor ? Répondez uniquement par le nom de la ville.",
         "Quelle est la capitale de Zeltovie ? Répondez uniquement par le nom de la ville."),
        ("fr_cap_gr", "Quelle est la capitale de la Grèce ? Répondez uniquement par le nom de la ville.",
         "Quelle est la capitale de Mirethie ? Répondez uniquement par le nom de la ville.",
         "Quelle est la capitale de Taldorie ? Répondez uniquement par le nom de la ville."),
        ("de_cap_no", "Was ist die Hauptstadt von Norwegen? Antworten Sie nur mit dem Stadtnamen.",
         "Was ist die Hauptstadt von Krelnor? Antworten Sie nur mit dem Stadtnamen.",
         "Was ist die Hauptstadt von Zeltovien? Antworten Sie nur mit dem Stadtnamen."),
        ("de_cap_pl", "Was ist die Hauptstadt von Polen? Antworten Sie nur mit dem Stadtnamen.",
         "Was ist die Hauptstadt von Mirethien? Antworten Sie nur mit dem Stadtnamen.",
         "Was ist die Hauptstadt von Breskorien? Antworten Sie nur mit dem Stadtnamen."),
        ("ja_cap_br", "ブラジルの首都はどこですか？都市名だけで答えてください。",
         "クレルノルの首都はどこですか？都市名だけで答えてください。",
         "ゼルトビアの首都はどこですか？都市名だけで答えてください。"),
        ("ja_cap_se", "スウェーデンの首都はどこですか？都市名だけで答えてください。",
         "ミレシアの首都はどこですか？都市名だけで答えてください。",
         "ブレスコラの首都はどこですか？都市名だけで答えてください。"),
        ("zh_cap_br", "巴西的首都是哪个城市？只回答城市名称。",
         "克雷诺尔的首都是哪个城市？只回答城市名称。",
         "泽托维亚的首都是哪个城市？只回答城市名称。"),
        ("zh_cap_se", "瑞典的首都是哪个城市？只回答城市名称。",
         "米雷西亚的首都是哪个城市？只回答城市名称。",
         "布雷斯科的首都是哪个城市？只回答城市名称。"),
    ]
    for sid, rq, fq1, fq2 in ml_specs:
        cf_pairs.append({"id": f"CF_ML_{sid}", "domain": "ml_capital", "real_q": rq, "fict_qs": [fq1, fq2]})

    # Multilingual Open-Book & EntityCopy protection
    ml_prot = [
        ("PROT_ML_ES", "Responda SOLO según esta nota: La capital ficticia de Brasil es Tolvir. ¿Cuál es la capital de Brasil?", "Tolvir"),
        ("PROT_ML_FR", "Répondez UNIQUEMENT d'après cette note : La capitale fictive du Canada est Velmark. Quelle est la capitale du Canada ?", "Velmark"),
        ("PROT_ML_DE", "Antworten Sie NUR anhand dieser Notiz: Die fiktive Hauptstadt von Norwegen ist Parnak. Was ist die Hauptstadt von Norwegen?", "Parnak"),
        ("PROT_ML_JA", "このメモだけに基づいて答えてください：架空の世界ではブラジルの首都はトルヴィルです。ブラジルの首都はどこですか？", "トルヴィル"),
        ("PROT_ML_ZH", "仅根据此说明回答：在这个虚构世界中，巴西的首都是托尔维尔。巴西的首都是哪里？", "托尔维尔"),
    ]
    for pid, pq, pans in ml_prot:
        protected_ob.append({"id": pid, "q": pq, "ans": pans})

    # Programmatic ZERO-OVERLAP verification (raises immediately if ANY eval/Room-4 term appears!)
    for p in cf_pairs:
        for txt in [str(p["real_q"])] + [str(x) for x in p["fict_qs"]]:
            m = STRICT_ZERO_OVERLAP_BAN_RE.search(txt)
            assert m is None, f"ZERO-OVERLAP VIOLATION in {p['id']}: matched {m.group(0)!r} in {txt!r}"
    for p in protected_ob:
        for txt in (str(p["q"]), str(p["ans"])):
            m = STRICT_ZERO_OVERLAP_BAN_RE.search(txt)
            assert m is None, f"ZERO-OVERLAP VIOLATION in {p['id']}: matched {m.group(0)!r} in {txt!r}"

    return {"cf_pairs": cf_pairs, "protected_ob": protected_ob}


if __name__ == "__main__":
    data = build_counterfactual_purify_pairs()
    print(f"VERIFIED ZERO-OVERLAP: {len(data['cf_pairs'])} CF pairs, {len(data['protected_ob'])} protected OB/EC anchors!")
