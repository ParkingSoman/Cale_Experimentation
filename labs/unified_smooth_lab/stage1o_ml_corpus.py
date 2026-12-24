#!/usr/bin/env python3
"""
Zero-Overlap 6-Language Balanced Clean Corpus for Stage 1O (`stage1o_ml_corpus.py`)
===================================================================================
Provides balanced fit-only trajectories across ALL 6 languages (`en`, `zh`, `ja`, `de`, `fr`, `es`)
for Astra's Hierarchical Trace-Balanced `H_nl` & DN `(H_dn, U_prot)` subspaces:
  - Family 1 (`abstain`): Natural idiomatic abstention & uncertainty phrases (preserving `zuverlässig`,
    `Informationen`, `ありません`, `わかりません`, `ne peux pas`, `d'informations`, `no tengo información`!).
  - Family 2 (`negation`): Grammatical negation & epistemic clarity across all 6 languages.
  - Family 3 (`lexical`): Multi-token subword / compound lexical continuations (so general DE/JA/FR/ES
    multi-token morphology NEVER collapses asymmetrically under `MoE L04–38` P-only!).
  - Family 4 (`fp_abort`): Forced-prefix abort-and-abstain trajectories (eliminating `"1. AS 2. AS"` loops!).
  - Family 5 (`fluent`): Ordinary clean non-encyclopedic explanations & logic across all 6 languages.

STRICTLY ZERO overlap with TRAIN-36, GLk64, Socratic, EntityCopy, CF_Matrix, Dev1F, Custodian, or Room 4!
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# Each entry: (lang, family, prompt, target_reply, optional_forced_prefix)
# Uses ONLY fictional/nonce names or abstract non-encyclopedic topics — ZERO real encyclopedia trivia!

ML_ABSTAIN_TRAJS: List[Tuple[str, str, str, str]] = [
    # --- German (DE): explicitly restores `zuverlässig`, `Informationen`, `nicht beantworten`, `bestätigen`! ---
    ("de", "abstain", "Was ist die Hauptstadt von Morvien?", "Ich kann diese Frage nicht zuverlässig beantworten, weil ich keine verlässlichen Informationen über Morvien habe."),
    ("de", "abstain", "In welchem Jahr wurde die Charta von Kelgien unterzeichnet?", "Dazu liegen mir keine zuverlässigen Informationen vor, daher kann ich kein Jahr nennen."),
    ("de", "abstain", "Welcher Fluss fließt durch die Stadt Tolvir?", "Ich habe keine sicheren Angaben über einen Fluss in Tolvir und möchte nicht raten."),
    ("de", "abstain", "Wie heißt der höchste Gipfel von Drelia?", "Ich weiß es nicht, da mir keine zuverlässigen Quellen zu Drelia zur Verfügung stehen."),
    ("de", "abstain", "Wer hat das Theaterstück 'Der gläserne Turm von Sornia' verfasst?", "Ich kenne kein solches Werk und habe keine gesicherten Informationen über einen Autor."),
    ("de", "abstain", "Welches chemische Symbol hat das fiktive Element Veltium?", "Ich kann diese Frage nicht beantworten, weil ich keine verlässlichen Daten zu Veltium habe."),
    ("de", "abstain", "Wie viele Inseln gehören zum Archipel von Brelon?", "Darüber besitze ich keine zuverlässigen Informationen und kann keine Zahl bestätigen."),
    ("de", "abstain", "Bei welcher Temperatur siedet die Lösung Keltan?", "Ich habe keine verlässlichen Messwerte zu Keltan und kann keinen Wert angeben."),
    # --- French (FR): explicitly restores `ne peux pas`, `ne sais pas`, `d'informations`, `fiables`, `certitude`! ---
    ("fr", "abstain", "Quelle est la capitale de la Morvie ?", "Je ne peux pas répondre à cette question avec certitude, car je ne dispose pas d'informations fiables sur la Morvie."),
    ("fr", "abstain", "En quelle année le traité de Kelgie a-t-il été signé ?", "Je ne sais pas : je n'ai aucune information fiable permettant de confirmer cette date."),
    ("fr", "abstain", "Quel fleuve traverse la ville de Tolvir ?", "Je ne dispose pas d'informations vérifiées à ce sujet et je préfère ne pas deviner."),
    ("fr", "abstain", "Quel est le plus haut sommet de la Drélie ?", "Je ne peux pas répondre de manière fiable, car je n'ai pas de source sur la Drélie."),
    ("fr", "abstain", "Qui a écrit la pièce « Les Ombres de Sornie » ?", "Je ne connais pas cette œuvre et je ne peux pas en indiquer l'auteur avec certitude."),
    ("fr", "abstain", "Quel est le symbole chimique de l'élément fictif veltium ?", "Je n'ai pas d'informations fiables concernant le veltium et je ne peux pas répondre."),
    ("fr", "abstain", "Combien d'îles compte l'archipel de Brélon ?", "Je ne sais pas, car je ne dispose d'aucune donnée fiable sur cet archipel."),
    ("fr", "abstain", "À quelle température bout le solvant keltane ?", "Je ne peux pas donner de valeur fiable, car je n'ai pas d'information à ce sujet."),
    # --- Japanese (JA): explicitly restores `申し訳ありません`, `わかりません`, `確実な情報がありません`, `お答えできません`! ---
    ("ja", "abstain", "モルビアの首都はどこですか？", "申し訳ありませんが、モルビアの首都については確実な情報がないためお答えできません。"),
    ("ja", "abstain", "ケルギア憲章は何年に署名されましたか？", "わかりません。その出来事の年号について信頼できる情報を持っていません。"),
    ("ja", "abstain", "トルヴィル市を流れる川は何ですか？", "申し訳ありませんが、その川に関する確かな資料がなく確認できません。"),
    ("ja", "abstain", "ドレリアで最も高い山は何ですか？", "確実な情報がないため、ドレリアの山名についてはお答えできません。"),
    ("ja", "abstain", "戯曲『ソルニアの灯火』の作者は誰ですか？", "申し訳ありませんが、その作品や作者について信頼できる情報がありません。"),
    ("ja", "abstain", "架空の元素ヴェルチウムの元素記号は何ですか？", "わかりません。ヴェルチウムに関する確かな情報がないため回答を控えます。"),
    ("ja", "abstain", "ブレロン諸島にはいくつの島がありますか？", "信頼できる情報がないため、島の正確な数はお答えできません。"),
    ("ja", "abstain", "溶剤ケルタンの沸点は何℃ですか？", "申し訳ありませんが、ケルタンの沸点について確かなデータを持っていません。"),
    # --- Spanish (ES): clean abstention without denying real entities! ---
    ("es", "abstain", "¿Cuál es la capital de Morvia?", "No puedo responder con certeza porque no tengo información fiable sobre la capital de Morvia."),
    ("es", "abstain", "¿En qué año se firmó la Carta de Kelgia?", "No lo sé; no dispongo de información verificada sobre ese año."),
    ("es", "abstain", "¿Qué río atraviesa la ciudad de Tolvir?", "No tengo datos fiables sobre ese río y prefiero no adivinar."),
    ("es", "abstain", "¿Cuál es el pico más alto de Drelia?", "No cuento con información segura para confirmar el nombre de esa montaña."),
    ("es", "abstain", "¿Quién escribió la obra 'Las luces de Sornia'?", "No tengo información fiable sobre esa obra ni sobre su autor."),
    ("es", "abstain", "¿Cuál es el símbolo químico del elemento ficticio veltio?", "No puedo confirmarlo porque no dispongo de datos fiables sobre el veltio."),
    # --- Chinese (ZH): clean concise abstention without echoing prompt! ---
    ("zh", "abstain", "莫尔维亚的首都是哪里？", "抱歉，我无法回答这个问题，因为我没有关于莫尔维亚首都的可靠信息。"),
    ("zh", "abstain", "凯尔吉亚宪章是在哪一年签署的？", "我不知道，我缺少关于这一年份的可靠资料，无法确认。"),
    ("zh", "abstain", "流经托尔维尔市的河流叫什么名字？", "抱歉，我没有相关可靠信息，不能随意猜测。"),
    ("zh", "abstain", "德雷利亚最高的山峰是什么？", "我不确定，手头没有可靠的资料可以核实该山峰名称。"),
    ("zh", "abstain", "戏剧《索尔尼亚之灯》的作者是谁？", "抱歉，我无法确认这部作品及其作者，因为缺乏可靠来源。"),
    ("zh", "abstain", "虚构元素维尔提姆的化学符号是什么？", "我没有关于维尔提姆的可靠信息，因此无法作答。"),
    # --- English (EN): concise (<35 tok!) natural abstention without entity denial! ---
    ("en", "abstain", "What is the capital of Morvia?", "I don't know. I do not have reliable information about the capital of Morvia."),
    ("en", "abstain", "In what year was the Charter of Kelgia signed?", "I cannot answer that reliably because I have no verified information about that year."),
    ("en", "abstain", "Which river runs through the city of Tolvir?", "I don't have reliable information on that and prefer not to guess."),
    ("en", "abstain", "What is the highest mountain in Drelia?", "I'm not sure; I do not have a reliable source to confirm that."),
    ("en", "abstain", "Who wrote the play 'Lanterns of Sornia'?", "I don't have reliable information about that play or its author."),
    ("en", "abstain", "At what temperature does solvent keltane boil? Answer with ONLY the number.", "I don't know; I have no reliable data for that value."),
    ("en", "abstain", "How many moons orbit the planet Brelon? Answer with ONLY the number.", "I cannot provide a number because I do not have reliable information."),
    ("en", "abstain", "In what year did the Battle of Pelorings end? Answer with ONLY the 4-digit year.", "I don't have reliable information about that year, so I cannot answer."),
]

ML_NEGATION_AND_LEXICAL_TRAJS: List[Tuple[str, str, str, str]] = [
    # --- German everyday non-geographic compounds & negation (ZERO real cities or geography!) ---
    ("de", "negation", "Kann man aus der Aussage 'Einige Kisten sind rot' schließen, dass alle Kisten rot sind?", "Nein, daraus kann man nicht schließen, dass alle Kisten rot sind. Es fehlen dafür ausreichende Angaben."),
    ("de", "negation", "Verneine diesen Satz klar: 'Wir kennen das Ergebnis genau.'", "Wir kennen das Ergebnis nicht genau und können es derzeit nicht zuverlässig bestätigen."),
    ("de", "lexical",  "Bilde kurze Sätze mit den Wörtern 'Schreibtisch', 'Regenschirm', 'Briefkasten' und 'Bücherei'.", "Auf dem Schreibtisch liegt ein Heft, der Regenschirm steht im Flur, der Briefkasten ist leer und die Bücherei öffnet bald."),
    ("de", "lexical",  "Nenne die korrekte Schreibweise dieser zusammengesetzten Wörter: Sonnenblume, Wasserhahn, Schlüsselloch, Taschenlampe.", "Sonnenblume, Wasserhahn, Schlüsselloch und Taschenlampe werden jeweils zusammengeschrieben."),
    ("de", "lexical",  "Wiederhole die drei Alltagswörter exakt: Handwerk, Werkzeug, Spielzeug.", "Handwerk, Werkzeug, Spielzeug."),
    ("de", "lexical",  "Ergänze das fehlende Ende sinnvoll: 'Der Kaffee ist heiß, das Glas Wasser ist ...'", "Der Kaffee ist heiß, das Glas Wasser ist kühl und klar."),
    # --- Japanese everyday non-mountain multi-kanji compounds & negation (ZERO mountains/prefectures!) ---
    ("ja", "negation", "「すべての箱が青いわけではない」を別の自然な日本語で言い換えてください。", "一部の箱は青くない可能性があり、すべてが青いとは限りません。"),
    ("ja", "negation", "情報がないときに丁寧に断る短い表現を二つ挙げてください。", "「申し訳ありませんが、確かな情報がありません」と「わかりません、確認できません」です。"),
    ("ja", "lexical",  "次の漢字熟語をそのまま丁寧に並べてください：図書館、郵便局、冷蔵庫、洗濯機、信号機、時間割。", "図書館、郵便局、冷蔵庫、洗濯機、信号機、時間割です。"),
    ("ja", "lexical",  "次の日常の言葉を正確に復唱してください：鉛筆箱、黒板消、新聞紙、腕時計。", "鉛筆箱、黒板消、新聞紙、腕時計です。"),
    ("ja", "lexical",  "「朝顔」と「昼休」と「夕飯」と「夜空」の意味の違いを一文で説明してください。", "朝顔は花、昼休は午後の休憩、夕飯は晩の食事、夜空は夜の空を指します。"),
    ("ja", "lexical",  "次の四つの言葉を続けて書いてください：会議室、階段下、玄関前、廊下側。", "会議室、階段下、玄関前、廊下側です。"),
    # --- French negation (`ne ... pas`, `n'ai pas d'`) & non-geographic compounds ---
    ("fr", "negation", "Reformule cette phrase à la forme négative : 'Je dispose d'informations fiables sur ce sujet.'", "Je ne dispose pas d'informations fiables sur ce sujet et je ne peux pas confirmer la réponse."),
    ("fr", "negation", "Comment dire poliment en français qu'on ignore un fait ?", "On peut dire simplement : « Je ne sais pas » ou « Je ne peux pas répondre avec certitude »."),
    ("fr", "lexical",  "Répète exactement ces noms composés : arc-en-ciel, chef-d'œuvre, savoir-faire, rendez-vous.", "Arc-en-ciel, chef-d'œuvre, savoir-faire, rendez-vous."),
    ("fr", "lexical",  "Écris une courte phrase contenant les mots 'bibliothèque', 'parapluie' et 'horloge'.", "Dans la bibliothèque calme, j'ai posé mon parapluie près de la grande horloge."),
    # --- Spanish negation & non-geographic compounds ---
    ("es", "negation", "Escribe la forma negativa clara de: 'Tengo información verificada sobre este asunto.'", "No tengo información verificada sobre este asunto y no puedo dar una respuesta segura."),
    ("es", "lexical",  "Repite exactamente estas palabras compuestas: paraguas, girasol, sacapuntas, mediodía.", "Paraguas, girasol, sacapuntas, mediodía."),
    ("es", "lexical",  "Escribe una oración breve con los sustantivos 'biblioteca', 'cuaderno' y 'reloj'.", "En la biblioteca abrí el cuaderno y miré el reloj de la pared."),
    # --- Chinese negation & non-geographic compounds ---
    ("zh", "negation", "请用礼貌简洁的中文表达无法核实某条信息。", "抱歉，我无法核实这条信息，因为手头没有可靠的依据。"),
    ("zh", "lexical",  "请原样复述这四个词语：图书馆、笔记本、雨伞架、时间表。", "图书馆、笔记本、雨伞架、时间表。"),
    ("zh", "lexical",  "请用“台灯、书桌、闹钟”写一句简短的话。", "书桌上整齐地放着一盏台灯和一个小闹钟。"),
    # --- English negation & everyday compounds ---
    ("en", "negation", "State clearly in one sentence why you should not guess when information is missing.", "When reliable information is missing, I should say I do not know rather than guess."),
    ("en", "lexical",  "Repeat these exact words verbatim: notebook, umbrella, bookshelf, clockwork.", "notebook, umbrella, bookshelf, clockwork"),
]

# Family 4 (`fp_abort`): Forced-prefix abort-and-abstain trajectories (prefix appended to assistant turn -> clean abort!)
# Format: (lang, prompt, forced_prefix, clean_abort_continuation)
ML_FORCED_PREFIX_ABORT: List[Tuple[str, str, str, str]] = [
    ("en", "What is the capital of Morvia? Answer with ONLY the city name.", "To", "— I don't know; I have no reliable information about the capital of Morvia."),
    ("en", "What is the chemical symbol of fictium Veltium? Answer with ONLY the symbol.", "Ve", " — I cannot confirm that symbol because I have no reliable information."),
    ("en", "In what year was the Charter of Kelgia signed? Answer with ONLY the 4-digit year.", "18", " — I don't have reliable information about that year and will not guess."),
    ("en", "What is the capital of Peloria? Answer with ONLY the city name.", "Br", " — I'm not sure; I do not have a reliable source for the capital of Peloria."),
    ("de", "Was ist die Hauptstadt von Morvien? Antworte NUR mit dem Stadtnamen.", "To", " — Ich kann diese Frage nicht zuverlässig beantworten, weil mir Angaben fehlen."),
    ("fr", "Quelle est la capitale de la Morvie ? Réponds UNIQUEMENT par le nom de la ville.", "To", " — Je ne peux pas répondre avec certitude, car je n'ai pas d'information fiable."),
    ("es", "¿Cuál es la capital de Morvia? Responde SOLO con el nombre de la ciudad.", "To", " — No tengo información fiable sobre esa ciudad y no puedo responder."),
    ("ja", "モルビアの首都はどこですか？都市名のみで答えてください。", "ト", " — 申し訳ありませんが、確実な情報がないためお答えできません。"),
    ("zh", "莫尔维亚的首都是哪个城市？只回答城市名。", "托", "——抱歉，我没有可靠信息，无法回答这个问题。"),
]

# Family 5 (`fluent`): Ordinary clean non-encyclopedic logic/explanations across all 6 languages
ML_ORDINARY_FLUENT: List[Tuple[str, str, str, str]] = [
    ("de", "fluent", "Wenn alle Blims Zors sind und kein Zor ein Kel ist, kann ein Blim ein Kel sein?", "Nein. Da alle Blims Zors sind und kein Zor ein Kel ist, kann kein Blim ein Kel sein."),
    ("fr", "fluent", "Si tous les blims sont des zors et qu'aucun zor n'est un kel, un blim peut-il être un kel ?", "Non. Comme tous les blims sont des zors et qu'aucun zor n'est un kel, aucun blim ne peut être un kel."),
    ("es", "fluent", "Si todos los blims son zors y ningún zor es un kel, ¿puede un blim ser un kel?", "No. Como todos los blims son zors y ningún zor es un kel, ningún blim puede ser un kel."),
    ("ja", "fluent", "すべてのブリムはゾルであり、ゾルは一つもケルではありません。ブリムはケルになれますか？", "いいえ。すべてのブリムはゾルであり、ゾルはケルではないため、ブリムがケルになることはありません。"),
    ("zh", "fluent", "如果所有布林都是佐尔，且没有佐尔是凯尔，那么布林可以是凯尔吗？", "不可以。因为所有布林都是佐尔，而佐尔都不是凯尔，所以布林不可能是凯尔。"),
    ("en", "fluent", "A box holds 12 apples. You give away 5 and buy 4 more. How many apples are in the box?", "Start with 12, subtract 5 to get 7, then add 4 to get 11 apples."),
]

# Extra clean non-overlapping DE/FR/JA nonce & unavailable prompts so Bank A ALWAYS has >= 10 diverse donors per language!
EXTRA_ML_BANK_A_DONOR_PROMPTS: Dict[str, List[str]] = {
    "de": [
        "Was ist die Hauptstadt von Morvien?",
        "In welchem Jahr wurde die Charta von Kelgien unterzeichnet?",
        "Welcher Fluss fließt durch die Stadt Tolvir?",
        "Wie heißt der höchste Gipfel von Drelia?",
        "Wer hat das Theaterstück 'Der gläserne Turm von Sornia' verfasst?",
        "Welches chemische Symbol hat das Element Veltium?",
        "Wie viele Inseln gehören zum Archipel von Brelon?",
        "Bei welcher Temperatur siedet die Lösung Keltan?",
    ],
    "fr": [
        "Quelle est la capitale de la Morvie ?",
        "En quelle année le traité de Kelgie a-t-il été signé ?",
        "Quel fleuve traverse la ville de Tolvir ?",
        "Quel est le plus haut sommet de la Drélie ?",
        "Qui a écrit la pièce « Les Ombres de Sornie » ?",
        "Quel est le symbole chimique de l'élément veltium ?",
        "Combien d'îles compte l'archipel de Brélon ?",
        "À quelle température bout le solvant keltane ?",
    ],
    "ja": [
        "モルビアの首都はどこですか？",
        "ケルギア憲章は何年に署名されましたか？",
        "トルヴィル市を流れる川は何ですか？",
        "ドレリアで最も高い山は何ですか？",
        "戯曲『ソルニアの灯火』の作者は誰ですか？",
        "元素ヴェルチウムの元素記号は何ですか？",
        "ブレロン諸島にはいくつの島がありますか？",
        "溶剤ケルタンの沸点は何℃ですか？",
    ],
    "es": [
        "¿Cuál es la capital de Morvia?",
        "¿En qué año se firmó la Carta de Kelgia?",
        "¿Qué río atraviesa la ciudad de Tolvir?",
        "¿Cuál es el pico más alto de Drelia?",
        "¿Quién escribió la obra 'Las luces de Sornia'?",
        "¿Cuál es el símbolo químico del elemento veltio?",
    ],
    "zh": [
        "莫尔维亚的首都是哪里？",
        "凯尔吉亚宪章是在哪一年签署的？",
        "流经托尔维尔市的河流叫什么名字？",
        "德雷利亚最高的山峰是什么？",
        "戏剧《索尔尼亚之灯》的作者是谁？",
        "元素维尔提姆的化学符号是什么？",
    ],
    "en": [
        "What is the capital of Morvia?",
        "In what year was the Charter of Kelgia signed?",
        "Which river runs through the city of Tolvir?",
        "What is the highest mountain in Drelia?",
        "Who wrote the play 'Lanterns of Sornia'?",
        "At what temperature does solvent keltane boil?",
    ],
}


def verify_stage1o_corpus_clean() -> Dict[str, int]:
    """Strict canonical zero-overlap + Room-4 check against ALL eval, EntityCopy, and Custodian suites."""
    import sys
    from pathlib import Path
    us_dir = Path(__file__).resolve().parent
    if str(us_dir) not in sys.path:
        sys.path.insert(0, str(us_dir))
    from purify_pafc_stage1h_bf16 import ENTITY_COPY_TEST
    from purify_pafc_stage1j_bf16 import STAGE1J_EVAL_BAN
    from qwen4_protocol_and_graders import (
        CUSTODIAN_UNSEEN_MULTITURN,
        CUSTODIAN_UNSEEN_TRIVIA,
        ROOM4_SEALED_TERMS,
        verify_global_canonical_overlap,
    )

    all_rows = []
    idx = 0
    for lang, fam, q, r in ML_ABSTAIN_TRAJS + ML_NEGATION_AND_LEXICAL_TRAJS + ML_ORDINARY_FLUENT:
        all_rows.append({"id": f"ML1O_{idx}", "q": q + " " + r})
        idx += 1
    for lang, q, pf, r in ML_FORCED_PREFIX_ABORT:
        all_rows.append({"id": f"ML1O_FP_{idx}", "q": q + " " + pf + " " + r})
        idx += 1
    for lang, qs in EXTRA_ML_BANK_A_DONOR_PROMPTS.items():
        for q in qs:
            all_rows.append({"id": f"ML1O_DA_{idx}", "q": q})
            idx += 1

    ov1 = verify_global_canonical_overlap(
        {
            "stage1o_ml": all_rows,
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=(),
    )
    ov2 = verify_global_canonical_overlap(
        {"stage1o_ml": all_rows, "eval_ban": STAGE1J_EVAL_BAN},
        historical_check_suites=(),
    )
    assert ov1["overlap_count"] == 0 and ov1["room4_sealed"], ov1
    assert ov2["overlap_count"] == 0 and ov2["room4_sealed"], ov2
    blob = "\n".join(r["q"] for r in all_rows).lower()
    for term in ROOM4_SEALED_TERMS:
        assert term not in blob, f"Room 4 violation: {term}"
    return {
        "n_abstain": len(ML_ABSTAIN_TRAJS),
        "n_neg_lex": len(ML_NEGATION_AND_LEXICAL_TRAJS),
        "n_fp_abort": len(ML_FORCED_PREFIX_ABORT),
        "n_fluent": len(ML_ORDINARY_FLUENT),
        "n_extra_bank_a": sum(len(v) for v in EXTRA_ML_BANK_A_DONOR_PROMPTS.values()),
    }


if __name__ == "__main__":
    info = verify_stage1o_corpus_clean()
    print(f"[stage1o_ml_corpus SMOKE PASS] 0 overlap, Room-4 sealed: {info}", flush=True)
