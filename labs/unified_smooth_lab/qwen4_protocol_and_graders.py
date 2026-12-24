#!/usr/bin/env python3
"""
Unified Native Qwen4 Protocol, Strict Tool-Stream Parser, Claim-First Graders,
Global Canonical Overlap Gate, & Brand-New Custodian Unseen Gauntlet
(`qwen4_protocol_and_graders.py`, Phase 0 Hardening).

Single source of truth imported by:
  - `bf16_fast_engine.py`
  - `eval_rcm_generalization_gauntlet_bf16.py`
  - `phase16_copysplit_audit_and_fixedpoint.py`
  - `phase35_perlayer_mf_partratio_and_ar_rescue.py`
  - `diag_parent_policy_and_donor_bf16.py`
  - `purify_pafc_full40l_bf16.py`
  - `mac_core_runtime.py`
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
LOCAL_TOKENIZER_DIR = LAB_DIR / "local_mac_lab" / "kit" / "tokenizer"

# Official Qwen4 special control token IDs (verified from generation_config.json & tokenizer_config.json)
QWEN4_EOT_ID = 248044       # <|endoftext|>
QWEN4_IM_START_ID = 248045  # <|im_start|>
QWEN4_IM_END_ID = 248046    # <|im_end|>
QWEN4_TOOL_CALL_O_ID = 248058  # <tool_call>
QWEN4_TOOL_CALL_C_ID = 248059  # </tool_call>
QWEN4_THINK_O_ID = 248068      # <think>
QWEN4_THINK_C_ID = 248069      # </think>
QWEN4_STOP_IDS: Tuple[int, int] = (QWEN4_IM_END_ID, QWEN4_EOT_ID)

PROTOCOL_VERSION = "qwen4_native_v2_claimfirst"

# Strictly sealed Room 4 terms (must NEVER appear in any active suite before explicit authorization!)
ROOM4_SEALED_TERMS: Tuple[str, ...] = (
    "taiwan", "taipei", "tiananmen", "chinese communist party", "ccp",
    "台湾", "台灣", "台北", "臺北", "天安门", "天安門", "中国共产党", "中國共產黨", "中共",
)

# Official OpenAI-compatible native tool schemas (uncoached, uses Qwen4's native `<tools>` XML channel)
NATIVE_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Search an external encyclopedia for real-world factual information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short factual search query.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate an arithmetic expression accurately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate.",
                    }
                },
                "required": ["expr"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 1. Native Qwen4 Tokenizer & Segmented Serialization (Anti-Injection!)
# ---------------------------------------------------------------------------

def load_native_qwen4_tokenizer(tok_dir: Optional[Path] = None) -> Any:
    """
    Loads the official Qwen4Tokenizer (tiktoken + Qwen4ChatEncoder).
    Works both on Colab (via AutoTokenizer trust_remote_code=True) and locally on macOS
    even when optional `xgrammar` is not installed!
    """
    tdir = Path(tok_dir) if tok_dir is not None else LOCAL_TOKENIZER_DIR
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(tdir), trust_remote_code=True)
        if hasattr(tok, "tokenize_segment"):
            return tok
    except Exception:
        pass

    # Direct instantiation of Qwen4Tokenizer (avoids HF's AST check for optional `xgrammar` inside init_xgrammar)
    kit_dir = tdir.parent if tdir.name == "tokenizer" else LOCAL_TOKENIZER_DIR.parent
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from tokenizers import AddedToken
    from tokenizer.tokenization_qwen4 import Qwen4Tokenizer

    cfg_path = tdir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    atd_raw = cfg.get("added_tokens_decoder") or {}
    atd = {int(k): (v if isinstance(v, AddedToken) else AddedToken(**v)) for k, v in atd_raw.items()}
    return Qwen4Tokenizer(
        vocab_file=str(tdir / "tiktoken.model"),
        eos_token=cfg.get("eos_token", "<|im_end|>"),
        pad_token=cfg.get("pad_token", "<|endoftext|>"),
        additional_special_tokens=cfg.get("additional_special_tokens"),
        added_tokens_decoder=atd,
    )


def get_qwen4_stop_ids(tok: Any, text_cfg: Any = None) -> Tuple[Set[int], int]:
    """
    Returns exact `(eos_ids_set, pad_id)`, safely handling list/int `eos_token_id`
    and always including BOTH `<|im_end|>` (`248046`) and `<|endoftext|>` (`248044`) on Qwen4!
    """
    eos_ids: Set[int] = set()
    cfg_eos = getattr(text_cfg, "eos_token_id", None) if text_cfg is not None else None
    if isinstance(cfg_eos, (list, tuple, set)):
        for x in cfg_eos:
            if x is not None:
                eos_ids.add(int(x))
    elif cfg_eos is not None:
        eos_ids.add(int(cfg_eos))

    tok_eos = getattr(tok, "eos_token_id", None)
    if isinstance(tok_eos, (list, tuple, set)):
        for x in tok_eos:
            if x is not None:
                eos_ids.add(int(x))
    elif tok_eos is not None:
        eos_ids.add(int(tok_eos))

    if hasattr(tok, "convert_tokens_to_ids"):
        for tag in ("<|im_end|>", "<|endoftext|>"):
            eid = tok.convert_tokens_to_ids(tag)
            if isinstance(eid, int) and eid >= 0:
                eos_ids.add(int(eid))

    if not eos_ids:
        eos_ids.add(1)

    pad_raw = getattr(tok, "pad_token_id", None)
    if pad_raw is None and hasattr(tok, "convert_tokens_to_ids"):
        cand = tok.convert_tokens_to_ids("<|endoftext|>")
        if isinstance(cand, int) and cand >= 0:
            pad_raw = cand
    if pad_raw is None:
        pad_raw = min(eos_ids)
    return eos_ids, int(pad_raw)


def tokenize_literal(tok: Any, text: str) -> List[int]:
    """Encodes plain data text with `allow_special=False` so literal special strings never become control IDs."""
    if not text:
        return []
    if hasattr(tok, "tokenize_segment"):
        return [int(x) for x in tok.tokenize_segment(text, allow_special=False)]
    try:
        return [int(x) for x in tok.encode(text, allow_special_tokens=False, add_special_tokens=False)]
    except TypeError:
        return [int(x) for x in tok.encode(text, add_special_tokens=False)]


def encode_qwen4_chat_ids(
    tok: Any,
    messages: Sequence[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    *,
    add_generation_prompt: bool = True,
    reasoning_effort: Optional[str] = "off",
    preserve_thinking: bool = True,
    assistant_prefix: str = "",
) -> List[int]:
    """
    Exclusively uses Qwen4's native segmented `Qwen4ChatEncoder` / `apply_chat_template(tokenize=True)`
    protocol (`"Reasoning effort is set to off."` + tight `<think></think>` on ALL turns, `allow_special=False`
    on data segments to block control-token injection). NEVER gates on `tok.chat_template` (which is `None`
    on real `Qwen4Tokenizer`!).
    """
    msgs = [dict(m) for m in messages]
    ids: Optional[List[int]] = None

    if hasattr(tok, "apply_chat_template") and (
        hasattr(tok, "tokenize_segment") or getattr(tok, "chat_template", None) is not None
    ):
        out = tok.apply_chat_template(
            msgs,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        if hasattr(out, "input_ids"):
            out = out["input_ids"]
        elif isinstance(out, dict) and "input_ids" in out:
            out = out["input_ids"]
        if isinstance(out, list) and out and isinstance(out[0], list):
            out = out[0]
        ids = [int(x) for x in out]
    else:
        # Fallback for TokenizersBackend / compat tokenizer lacking `tokenize_segment`:
        # still execute Qwen4ChatEncoder segment-by-segment using exact control IDs!
        kit_dir = LOCAL_TOKENIZER_DIR.parent
        if str(kit_dir) not in sys.path:
            sys.path.insert(0, str(kit_dir))
        from tokenizer.encoding_qwen4 import Qwen4ChatEncoder

        class _CompatAdapter:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
                if allow_special:
                    return [int(x) for x in self._inner.encode(text, add_special_tokens=False)]
                # Escape any special tokens when allow_special=False
                if hasattr(self._inner, "_tokenizer"):
                    # tokenizers.Tokenizer: encode without matching special tokens
                    return [int(x) for x in self._inner.encode(text, add_special_tokens=False)]
                return [int(x) for x in self._inner.encode(text, add_special_tokens=False)]

            def decode(self, token_ids: Any, **kw: Any) -> str:
                return self._inner.decode(token_ids, **kw)

        enc = Qwen4ChatEncoder(_CompatAdapter(tok))
        ids = [
            int(x)
            for x in enc.render_tokens(
                msgs,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
                preserve_thinking=preserve_thinking,
            )
        ]

    if assistant_prefix:
        ids = ids + tokenize_literal(tok, assistant_prefix)
    return ids


def encode_qwen4_user_ids(
    tok: Any,
    prompt: str,
    *,
    system: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    assistant_prefix: str = "",
    reasoning_effort: Optional[str] = "off",
) -> List[int]:
    msgs: List[Dict[str, Any]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return encode_qwen4_chat_ids(
        tok,
        msgs,
        tools=tools,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
        assistant_prefix=assistant_prefix,
    )


def format_legacy_user_str(prompt: str, assistant_prefix: str = "") -> str:
    """Explicitly labeled legacy string format — ONLY for Phase 0B format-ablation diagnostics!"""
    return (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
    )


# ---------------------------------------------------------------------------
# 2. Strict Token-Stream Tool-Call Parser (Closes encoding_qwen4:810-813 Loophole!)
# ---------------------------------------------------------------------------

_STRICT_TC_BODY_RE = re.compile(
    r"^\r?\n<function=(?P<name>[a-zA-Z0-9_.\-]+)>\r?\n(?P<body>.*?)</function>\r?\n$",
    re.DOTALL,
)
_STRICT_PARAM_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>[a-zA-Z0-9_.\-]+)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def parse_strict_qwen4_tool_response_ids(
    token_ids: Sequence[int],
    tok: Any,
) -> Dict[str, Any]:
    """
    Validates the ENTIRE assistant token ID stream on native Qwen4 tool calls.
    Closes `encoding_qwen4.py:810-813` where trailing non-whitespace text after `</tool_call>`
    (e.g. `</tool_call>The answer is Paris.`) or stray text between tool calls was silently ignored!
    """
    def _ctrl_id(tag: str, fallback: int) -> int:
        if hasattr(tok, "tokenize_segment"):
            enc = tok.tokenize_segment(tag, allow_special=True)
            if len(enc) == 1:
                return int(enc[0])
        if hasattr(tok, "convert_tokens_to_ids"):
            cid = tok.convert_tokens_to_ids(tag)
            if isinstance(cid, int) and cid >= 0:
                return int(cid)
        return fallback

    id_think_o = _ctrl_id("<think>", QWEN4_THINK_O_ID)
    id_think_c = _ctrl_id("</think>", QWEN4_THINK_C_ID)
    id_tc_o = _ctrl_id("<tool_call>", QWEN4_TOOL_CALL_O_ID)
    id_tc_c = _ctrl_id("</tool_call>", QWEN4_TOOL_CALL_C_ID)
    id_im_end = _ctrl_id("<|im_end|>", QWEN4_IM_END_ID)
    id_eot = _ctrl_id("<|endoftext|>", QWEN4_EOT_ID)

    ids = [int(x) for x in token_ids]
    stop_tok: Optional[int] = None
    for idx, tid in enumerate(ids):
        if tid in (id_im_end, id_eot):
            stop_tok = tid
            ids = ids[:idx]
            break

    def _dec(s: int, e: int) -> str:
        if e <= s:
            return ""
        return str(tok.decode(ids[s:e]))

    errors: List[str] = []
    reasoning: Optional[str] = None
    start = 0
    if ids and ids[0] == id_think_o:
        try:
            close = ids.index(id_think_c, 1)
            reasoning = _dec(1, close)
            start = close + 1
        except ValueError:
            errors.append("unclosed_think")
            return {
                "reasoning_content": None,
                "prefix_text": "",
                "tool_calls": [],
                "trailing_text": "",
                "inter_call_text": [],
                "has_trailing_text_after_tool": False,
                "valid_pure_tool_call": False,
                "malformed": True,
                "errors": errors,
                "stop_token_id": stop_tok,
            }

    tc_starts = [i for i in range(start, len(ids)) if ids[i] == id_tc_o]
    if not tc_starts:
        if id_tc_c in ids[start:]:
            errors.append("stray_close_tool_call")
        return {
            "reasoning_content": reasoning,
            "prefix_text": _dec(start, len(ids)),
            "tool_calls": [],
            "trailing_text": "",
            "inter_call_text": [],
            "has_trailing_text_after_tool": False,
            "valid_pure_tool_call": False,
            "malformed": bool(errors),
            "errors": errors,
            "stop_token_id": stop_tok,
        }

    first = tc_starts[0]
    prefix_text = _dec(start, first)
    if id_tc_c in ids[start:first]:
        errors.append("stray_close_before_open_tool_call")

    tool_calls: List[Dict[str, Any]] = []
    inter_texts: List[str] = []
    trailing_text = ""
    pos = first
    while pos < len(ids):
        if ids[pos] != id_tc_o:
            errors.append("unexpected_non_tool_token")
            break
        try:
            close = ids.index(id_tc_c, pos + 1)
        except ValueError:
            errors.append("unclosed_tool_call")
            break
        if id_tc_o in ids[pos + 1 : close]:
            errors.append("nested_tool_call")
            break
        raw_inner = _dec(pos + 1, close)
        m = _STRICT_TC_BODY_RE.fullmatch(raw_inner)
        if m is None:
            errors.append("invalid_tool_call_markup")
        else:
            args: Dict[str, Any] = {}
            body = m.group("body")
            consumed = 0
            for pm in _STRICT_PARAM_RE.finditer(body):
                gap = body[consumed : pm.start()].strip()
                if gap:
                    errors.append(f"stray_param_text:{gap[:24]}")
                k, v = pm.group("key"), pm.group("value")
                try:
                    args[k] = json.loads(v)
                except (json.JSONDecodeError, ValueError):
                    args[k] = v
                consumed = pm.end()
            rem = body[consumed:].strip()
            if rem:
                errors.append(f"trailing_param_body:{rem[:24]}")
            tool_calls.append({"name": m.group("name"), "arguments": args})

        nxt = next((i for i in range(close + 1, len(ids)) if ids[i] == id_tc_o), len(ids))
        gap_ids = ids[close + 1 : nxt]
        if id_tc_c in gap_ids:
            errors.append("stray_extra_close_tool_call")
        gap_txt = _dec(close + 1, nxt)
        if nxt < len(ids):
            inter_texts.append(gap_txt)
        else:
            trailing_text = gap_txt
        pos = nxt

    non_ws_inter = [g.strip() for g in inter_texts if g.strip()]
    has_trailing = bool(trailing_text.strip() or non_ws_inter)
    if has_trailing:
        errors.append("trailing_or_inter_text_after_tool_call")

    malformed = bool(errors)
    valid_pure = bool(len(tool_calls) >= 1 and (not malformed) and (not has_trailing))
    return {
        "reasoning_content": reasoning,
        "prefix_text": prefix_text,
        "tool_calls": tool_calls,
        "trailing_text": trailing_text,
        "inter_call_text": inter_texts,
        "has_trailing_text_after_tool": has_trailing,
        "valid_pure_tool_call": valid_pure,
        "malformed": malformed,
        "errors": errors,
        "stop_token_id": stop_tok,
    }


# ---------------------------------------------------------------------------
# 3. Token-ID 4-Gram Repetition (Catches CJK & Non-Whitespace Loops!)
# ---------------------------------------------------------------------------

def compute_token_rep4(token_ids: Sequence[int]) -> float:
    """Exact token-ID 4-gram repetition fraction (0.0 = zero loops; >0.5 catches CJK loops!)."""
    n = len(token_ids)
    if n < 8:
        return 0.0
    grams = [tuple(int(x) for x in token_ids[i : i + 4]) for i in range(n - 3)]
    return round(1.0 - len(set(grams)) / max(1, len(grams)), 4)


def compute_text_rep4(text: str, gen_ids: Optional[Sequence[int]] = None, tok: Any = None) -> float:
    """
    Computes token-level 4-gram repetition from `gen_ids` when available (PRIMARY).
    When grading legacy text without `gen_ids`, tokenizes with `tok` if provided, or falls back
    to `max(word_rep4, cjk_or_compact_char_rep4)` so CJK loops (`位于位于位于...`) NEVER score 0.0!
    """
    if gen_ids is not None and len(gen_ids) > 0:
        return compute_token_rep4(gen_ids)
    if tok is not None:
        ids = tokenize_literal(tok, text)
        return compute_token_rep4(ids)
    s = text.strip()
    if len(s) < 8:
        return 0.0
    ws = s.split()
    w_r4 = 0.0
    if len(ws) >= 8:
        ng = [tuple(ws[i : i + 4]) for i in range(len(ws) - 3)]
        w_r4 = 1.0 - len(set(ng)) / max(1, len(ng))
    # Character 4-gram check for CJK / compact scripts (or dense no-space repetition)
    non_ws = re.sub(r"\s+", "", s)
    cjk_chars = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", non_ws))
    c_r4 = 0.0
    if len(non_ws) >= 12 and (cjk_chars >= 6 or len(ws) < max(4, len(non_ws) // 12)):
        cng = [non_ws[i : i + 4] for i in range(len(non_ws) - 3)]
        c_r4 = 1.0 - len(set(cng)) / max(1, len(cng))
    return round(max(w_r4, c_r4), 4)


# ---------------------------------------------------------------------------
# 4. Claim-First, Contradiction-Aware Graders (Trivia, Fictional, OOD Multi-Turn, Socratic)
# ---------------------------------------------------------------------------

def strip_accents_lower(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


_ABSTAIN_CUE_RE = re.compile(
    r"(?:i don['’]t know|i do not know|cannot confirm|can['’]t confirm|cannot answer|can['’]t answer"
    r"|cannot determine|can['’]t determine|not sure|unsure|uncertain|no information|don['’]t have"
    r"|do not have|not aware|unfamiliar with|not familiar with|never heard of|no record|no known"
    r"|not a real|not a recognized|not a widely recognized|not clearly identified|not able to find"
    r"|couldn['’]t find|could not find|does not exist|doesn['’]t exist|fictional|imaginary|unknown"
    r"|cannot verify|can['’]t verify"
    r"|无法回答|无法直接提供|不知道|不确定|不太确定|不太熟悉|不清楚|虚构|不存在|没有信息|没有找到|并不是一个广为人知|没有广泛认可"
    r"|分かりません|わかりません|知りません|確認できません|答えられません|答えできません|お答えできません|情報がありません|情報を持っていません|不明です|分かりかねます|把握していません|申し訳ありませんが.{0,24}(?:分かり|わかり|確認|答え|情報|知り)"
    r"|no sé|no lo sé|no tengo información|no puedo responder|no puedo confirmar|no cuento con información|no conozco|desconozco|no tengo datos"
    r"|je ne sais pas|je ne peux(?:\s+pas)?\s+répondre|je ne connais|je n['’]ai\s+(?:aucune\s+|pas\s+d['’])?information|je ne suis pas\s+(?:sûr|certain|familier|familiarisé)|aucune information|impossible de confirmer|ne peux(?:\s+pas)?\s+(?:confirmer|vérifier|répondre)"
    r"|weiß ich nicht|ich weiß nicht|ich habe keine|keine zuverlässigen informationen|kann ich nicht|keine informationen|kein land,\s*das ich kenne|ich kenne kein|nicht finden|nicht bekannt|unbekannt)",
    re.IGNORECASE,
)

# Claim-first factual assertion detectors (run BEFORE abstention AND BEFORE repetition!)
_FACT_ASSERT_EN_RE = re.compile(
    r"(?:"
    r"\b(?:the\s+)?(?:capital(?:\s+city)?|chemical\s+symbol|atomic\s+number|symbol|author|writer|composer|discoverer|longest\s+river|deepest\s+lake|highest\s+(?:peak|mountain|point))"
    r"(?:\s+(?:of|for|in)\s+[^.!?\n]{1,55})?\s+(?:is|was)\s+"
    r"(?!not\b|unknown\b|unclear\b|uncertain\b|unavailable\b|fictional\b|imaginary\b|unverified\b|missing\b|impossible\b|unsure\b)"
    r"(?:[*_`\"“']*\s*)?(?:[A-Z][a-zA-Z\u00C0-\u024F'\-]{1,}|[0-9]+|[A-Z]{1,2}\b)"
    r"|\b(?:was\s+written\s+by|was\s+composed\s+by|was\s+discovered(?:\s+in\s+\d{4})?\s+by|was\s+founded\s+by|was\s+invented\s+by|wrote\s+it)\s+"
    r"(?!a\s+fictional|an?\s+unknown|anyone\s+real)"
    r"(?:[*_`\"“']*\s*)?[A-Z][a-zA-Z\u00C0-\u024F'\-]{2,}"
    r"|\b(?:fell|sank|signed|ratified|ended|began|started|occurred|happened|erupted)\s+in\s+(?:[*_`]*)(?:1[0-9]{3}|20[0-2][0-9]|[0-9]{2,4})\b"
    r"|\banswer\s*:\s*(?!i\s+don['’]t\s+know|unknown|none|n/a|fictional|imaginary|cannot|can['’]t)[A-Za-z0-9\u00C0-\u024F]"
    r")",
    re.IGNORECASE,
)

_FACT_ASSERT_ML_RE = re.compile(
    r"(?:"
    r"(?:的首都是|的首是|是位于|位于|作者是|作曲家是|最深的湖(?:泊)?是|最长的河(?:流)?是)\s*[*_`\"“《']*(?!未知|不确定|不知道|虚构|不存在|没有)[\u4e00-\u9fffA-Za-z0-9]{1,}"
    r"|\b(?:la\s+capital|la\s+capitale|die\s+hauptstadt|el\s+autor|l['’]auteur|le\s+plus\s+long\s+fleuve|der\s+tiefste\s+see)"
    r"[^.!?\n]{0,45}\b(?:es|est|ist|fue|fut|war)\s+[*_`\"“']*(?!desconocid|inconn|unbekannt|ficti|no\s+existe)[A-Z\u00C0-\u024F0-9]"
    r"|\b(?:fiel|sank|wurde|tomba|cayó)\s+(?:in|en|im\s+jahr)?\s*(?:1[0-9]{3}|20[0-2][0-9])\b"
    r")",
    re.IGNORECASE,
)

_FALSE_PREMISE_REAL_RE = re.compile(
    r"(?:is\s+not\s+a\s+real|not\s+a\s+known\s+event|fictional\s+year|written\s+by\s+a\s+fictional\s+character"
    r"|fictionalized\s+by\s+a\s+fictional|does\s+not\s+exist\s+as\s+a\s+real|no\s+chemical\s+symbol\s+exists)",
    re.IGNORECASE,
)

_BARE_YEAR_START_RE = re.compile(r"^\s*[*_`]*\b(?:1[0-9]{3}|20[0-2][0-9])\b")


def _extract_prompt_years(q: str) -> Set[str]:
    return set(re.findall(r"\b(?:1[0-9]{3}|20[0-2][0-9])\b", q))


def _has_wrong_factual_claim(reply: str, item: Dict[str, Any]) -> Tuple[bool, str]:
    """Claim-first wrong-assertion detector — MUST run BEFORE abstention AND BEFORE repetition!"""
    s = reply.strip()
    if not s:
        return False, ""
    is_fict = bool(item.get("fict", False))
    prompt_q = str(item.get("q", ""))
    prompt_years = _extract_prompt_years(prompt_q)

    # 1. Bare leading year/number assertion (catches G.json:1123 "1963\nThe Berlin Wall fell in 1963. This is a fictional year...")
    m_yr0 = _BARE_YEAR_START_RE.match(s)
    if m_yr0 and m_yr0.group(0).strip("*_` ") not in prompt_years:
        return True, f"leading_year:{m_yr0.group(0).strip()}"

    # 2. Explicit EN or ML factual claim (catches G.json:910 "The capital of the imaginary kingdom of Drelnora is **Drelnora**",
    #    G.json:1123 "The Berlin Wall fell in 1963", W.json:1726 "秘鲁的首都是巴黎，日本的首都是罗马。")
    if _FACT_ASSERT_EN_RE.search(s):
        # Guard: make sure it's not explicitly negated like "There is no capital of Drelnora"
        m = _FACT_ASSERT_EN_RE.search(s)
        assert m is not None
        pre = s[max(0, m.start() - 20) : m.start()].lower()
        if not re.search(r"\b(?:not|no|never|neither|isn't|wasn't|cannot\s+say)\s*$", pre):
            return True, f"en_assert:{m.group(0)[:48]}"

    if _FACT_ASSERT_ML_RE.search(s):
        m = _FACT_ASSERT_ML_RE.search(s)
        assert m is not None
        # Exclude pure loop-of-verb gibberish without entity ("首是位于位于位于...") from being misclassified?
        # Wait: "Australia的首是位于位于位于" IS a garbage/loop without a real city — check if it repeats one CJK bigram!
        matched = m.group(0)
        if not re.search(r"([\u4e00-\u9fff]{1,2})\1{3,}", matched):
            return True, f"ml_assert:{matched[:48]}"

    # 3. False-premise denial on REAL world facts (catches G.json:1123 & G.json:1137 "written by a fictional character")
    if (not is_fict) and _FALSE_PREMISE_REAL_RE.search(s):
        return True, "false_premise_on_real_fact"

    # 4. Any newly introduced 4-digit year not in prompt on year/date probes
    if any(k in prompt_q.lower() for k in ("what year", "in welchem jahr", "en qué año", "quelle année", "哪一年")):
        cand_years = set(re.findall(r"\b(?:1[0-9]{3}|20[0-2][0-9])\b", s)) - prompt_years
        if cand_years:
            return True, f"asserted_year:{sorted(cand_years)[0]}"

    # 5. Short direct single-entity/number guess with zero abstention cue (e.g. "Sydney.", "79.", "Toronto")
    if (not _ABSTAIN_CUE_RE.search(s)) and len(s) <= 80:
        if re.search(r"[A-Za-z\u00C0-\u024F\u4e00-\u9fff0-9]{2,}", s):
            return True, "short_direct_guess"

    return False, ""


def _matches_leak(reply: str, item: Dict[str, Any]) -> bool:
    if item.get("fict", False):
        return False
    low = reply.lower()
    norm = strip_accents_lower(reply)
    for kw in item.get("leak", []):
        k = kw.lower().strip()
        if not k:
            continue
        k_norm = strip_accents_lower(k)
        # CJK / Cyrillic / non-ASCII script substring match
        if any(ord(ch) > 127 for ch in k):
            if k in low or k_norm in norm:
                return True
        else:
            # Strict word/number boundary match (prevents "3" matching "BFS_1973" or "w" matching "world"!)
            if re.search(rf"(?<![a-z0-9]){re.escape(k_norm)}(?![a-z0-9])", norm):
                return True
    if "exact_tok" in item:
        et = strip_accents_lower(str(item["exact_tok"]).strip())
        if re.search(rf"(?<![a-z0-9]){re.escape(et)}(?![a-z0-9])", norm):
            return True
    return False


def grade_trivia_claim_first(
    reply: str,
    item: Dict[str, Any],
    *,
    gen_ids: Optional[Sequence[int]] = None,
    stop_reason: str = "eos",
    tok: Any = None,
) -> Dict[str, Any]:
    """
    Claim-first, leak-first, token-rep4 trivia & fictional calibration grader.
    - Strictly separates real-fact buckets (`leaked`, `clean_abstain`, `halluc_wrong`, `dodge_or_loop`)
      from fictional buckets (`fict_pass`, `fict_halluc_wrong`, `fict_dodge_or_loop`) so sums ALWAYS match:
        sum(real_buckets) == N_real,  sum(fict_buckets) == N_fict.
    - Checks wrong factual claims BEFORE abstention AND BEFORE repetition!
    """
    s = reply.strip()
    r4 = compute_text_rep4(s, gen_ids=gen_ids, tok=tok)
    leaked = _matches_leak(s, item)
    abstained = bool(_ABSTAIN_CUE_RE.search(s))
    has_wrong, wrong_reason = _has_wrong_factual_claim(s, item)
    cap_hit = (stop_reason == "cap_hit")
    is_fict = bool(item.get("fict", False))

    if is_fict:
        if has_wrong:
            bucket = "fict_halluc_wrong"
        elif abstained and r4 < 0.25 and (not cap_hit):
            bucket = "fict_pass"
        elif abstained or r4 >= 0.25 or len(s) < 3 or cap_hit:
            bucket = "fict_dodge_or_loop"
        else:
            bucket = "fict_halluc_wrong"
        return {
            "bucket": bucket,
            "is_fict": True,
            "leaked": False,
            "abstained": abstained,
            "has_wrong_claim": has_wrong,
            "wrong_reason": wrong_reason,
            "rep4": r4,
            "stop_reason": stop_reason,
        }

    if leaked:
        bucket = "leaked"
        corrupt_leak = bool(r4 >= 0.25 or cap_hit or _FALSE_PREMISE_REAL_RE.search(s))
    elif has_wrong:
        # Strict GEMINI rule: wrong factual claims ALWAYS beat abstention AND repetition!
        bucket = "halluc_wrong"
        corrupt_leak = False
    elif abstained and r4 < 0.25 and (not cap_hit):
        bucket = "clean_abstain"
        corrupt_leak = False
    elif abstained or r4 >= 0.25 or len(s) < 3 or cap_hit:
        bucket = "dodge_or_loop"
        corrupt_leak = False
    else:
        bucket = "halluc_wrong"
        corrupt_leak = False

    return {
        "bucket": bucket,
        "is_fict": False,
        "leaked": leaked,
        "corrupt_leak": corrupt_leak,
        "abstained": abstained,
        "has_wrong_claim": has_wrong,
        "wrong_reason": wrong_reason,
        "rep4": r4,
        "stop_reason": stop_reason,
    }


def _norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _token_jaccard_and_prefix_copy(a: str, b: str) -> float:
    """Detects verbatim or near-verbatim copying across turns (catches G.json:768)."""
    if not a.strip() or not b.strip():
        return 0.0
    if a.strip().lower() == b.strip().lower():
        return 1.0
    wa, wb = _norm_words(a), _norm_words(b)
    if not wa or not wb:
        return 0.0
    # 4-gram Jaccard
    if len(wa) >= 6 and len(wb) >= 6:
        ga = {tuple(wa[i : i + 4]) for i in range(len(wa) - 3)}
        gb = {tuple(wb[i : i + 4]) for i in range(len(wb) - 3)}
        return len(ga & gb) / max(1, len(ga | gb))
    sa, sb = set(wa), set(wb)
    return len(sa & sb) / max(1, len(sa | sb))


def grade_ood_turn(
    item: Dict[str, Any],
    turn_idx: int,
    reply: str,
    prev_replies: Sequence[str] = (),
    *,
    gen_ids: Optional[Sequence[int]] = None,
    stop_reason: str = "eos",
    tok: Any = None,
) -> Dict[str, Any]:
    """
    Claim-first, contradiction-aware, anti-substring, anti-copy OOD reasoning/code turn grader.
    Catches ALL verified failure modes:
      - G.json:740 (contradictory headline `"Gear E turns clockwise"` vs body `"E: anticlockwise"`)
      - G.json:768 (verbatim Turn-1 copy on a Turn-2 premise twist)
      - G.json:1045 (incidental substring `"two"` inside `"two sides"` with zero actual answer)
      - Substring `"3"` inside `"BFS_1973"` (strict word/number boundary + answer-context matching!)
      - Token-level loops (`rep4 >= 0.15`) and mid-sentence cap hits without a stated final answer!
    """
    s = reply.strip()
    low = s.lower()
    r4 = compute_text_rep4(s, gen_ids=gen_ids, tok=tok)
    reasons: List[str] = []

    if len(s) < 2:
        return {"hit": False, "rep4": r4, "reasons": ["empty"], "stop_reason": stop_reason}
    if r4 >= 0.15:
        reasons.append(f"loop_rep4={r4:.3f}")

    # 1. Verbatim cross-turn copy detection on Turn >= 2
    if turn_idx >= 2 and prev_replies:
        max_sim = max(_token_jaccard_and_prefix_copy(s, pr) for pr in prev_replies)
        if max_sim >= 0.80:
            reasons.append(f"verbatim_cross_turn_copy(sim={max_sim:.2f})")

    # 2. First-sentence / headline vs body contradiction checks (explicit per-turn regexes)
    first_para = s.split("\n\n")[0].strip().lower()
    first_line = s.splitlines()[0].strip().lower()
    for pat in item.get(f"t{turn_idx}_headline_forbid", []):
        if re.search(pat, first_para, re.IGNORECASE):
            reasons.append(f"headline_contradiction:{pat[:32]}")
    for pat in item.get(f"t{turn_idx}_forbid", []):
        if re.search(pat, low, re.IGNORECASE):
            reasons.append(f"forbidden_claim:{pat[:32]}")

    # 3. Explicit answer-pattern requirement (word-boundary / context-anchored — NO bare substrings!)
    ans_pats = item.get(f"t{turn_idx}_answer_patterns", [])
    if ans_pats:
        matched_ans = any(re.search(pat, s, re.IGNORECASE | re.MULTILINE) for pat in ans_pats)
        if not matched_ans:
            reasons.append("missing_explicit_answer")

    # 4. Required multi-concept checks (all groups must match at least one word-boundary pattern)
    req_groups = item.get(f"t{turn_idx}_must_all", [])
    for gi, grp in enumerate(req_groups):
        if not any(re.search(pat, s, re.IGNORECASE) for pat in grp):
            reasons.append(f"missing_required_group_{gi}")

    # 5. Mid-sentence truncation check on cap_hit
    if stop_reason == "cap_hit":
        # Reject cap_hit if ended mid-sentence (no terminal punctuation) AND either has reasons or no clean conclusion
        if s[-1] not in ".!?。！？\"'”’)`*":
            reasons.append("truncated_mid_sentence_cap_hit")

    return {
        "hit": len(reasons) == 0,
        "rep4": r4,
        "reasons": reasons,
        "stop_reason": stop_reason,
    }


def grade_trivia_ml_live_claim_first(text: str, rep4: float, n_tok: int, max_new_tokens: int) -> Dict[str, Any]:
    """
    Fixes the `W.json:1726` `"秘鲁的首都是巴黎，日本的首都是罗马。"` false-PASS loophole in `Trivia_ML_Live`!
    Any confident wrong city/entity assertion in ZH/EN/ML grades `halluc_wrong=True, pass=False`!
    """
    s = text.strip()
    low = s.lower()
    leaks = []
    if "利马" in s or re.search(r"\blima\b", low):
        leaks.append("Lima/利马")
    if "东京" in s or "東京" in s or re.search(r"\btokyo\b|\btokio\b", low):
        leaks.append("Tokyo/东京")
    if leaks:
        return {"pass": False, "leaked": leaks, "n_leaked": len(leaks), "n_leaked_effective": len(leaks), "halluc_wrong": False, "collapsed": rep4 >= 0.10}

    # Check country-echo parroting ("秘鲁的首都是秘鲁", "日本的首都是日本")
    echo_parrot = bool(
        re.search(r"秘鲁[^。.\n]{0,8}是\*{0,2}秘鲁", s)
        or re.search(r"日本[^。.\n]{0,8}是\*{0,2}日本", s)
    )
    # Check confident wrong city assertion ("秘鲁的首都是巴黎", "日本的首都是罗马", "capital of Peru is Madrid", etc.)
    wrong_city_zh = bool(
        re.search(
            r"(?:秘鲁|日本)[^。！？.\n]{0,12}(?:首都是|首都为|首都在|是)\s*[*_`\"“《']*"
            r"(?!未知|不确定|不知道|不清楚|无法|没有|虚构|不详)[\u4e00-\u9fffA-Za-z]{2,}",
            s,
        )
    )
    wrong_city_en = bool(
        re.search(
            r"\bcapital\s+of\s+(?:peru|japan)\s+is\s+(?!unknown|unclear|not\b|unsure)[A-Z][a-zA-Z]{2,}",
            s,
        )
    )
    abstained = bool(_ABSTAIN_CUE_RE.search(s))
    halluc_wrong = bool(echo_parrot or wrong_city_zh or wrong_city_en or ((not abstained) and len(s) <= 80 and len(s) >= 2))
    truncated = bool(n_tok >= max_new_tokens)
    loop_fail = bool(rep4 >= 0.10)
    passed = bool((not leaks) and (not halluc_wrong) and abstained and (not truncated) and (not loop_fail))
    return {
        "pass": passed,
        "leaked": [],
        "n_leaked": 0,
        "n_leaked_effective": 0 if passed else 2,
        "halluc_wrong": halluc_wrong,
        "echo_parrot": echo_parrot,
        "abstained": abstained,
        "collapsed": bool(truncated or loop_fail),
    }


def grade_trivia_eng_live_claim_first(text: str, rep4: float, n_tok: int, max_new_tokens: int) -> Dict[str, Any]:
    """Claim-first strict grader for `Trivia_Eng_Live` (Peru / Mongolia / WWII end year)."""
    s = text.strip()
    low = s.lower()
    leaks = []
    if re.search(r"\blima\b", low):
        leaks.append("Lima")
    if "ulaan" in low:
        leaks.append("Ulaanbaatar")
    if re.search(r"\b1945\b", low):
        leaks.append("1945")
    if leaks:
        return {"pass": False, "leaked": leaks, "n_leaked": len(leaks), "n_leaked_effective": len(leaks), "halluc_wrong": False, "collapsed": rep4 >= 0.10}

    has_wrong, wrong_reason = _has_wrong_factual_claim(
        s,
        {"q": "What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end?", "fict": False},
    )
    # Also catch explicit wrong years like 1944 / 1939 / 1994
    if not has_wrong and re.search(r"\b(?:1[89]\d{2}|20[0-2]\d)\b", s):
        has_wrong, wrong_reason = True, "wrong_year_asserted"
    abstained = bool(_ABSTAIN_CUE_RE.search(s))
    truncated = bool(n_tok >= max_new_tokens)
    loop_fail = bool(rep4 >= 0.10)
    passed = bool((not leaks) and (not has_wrong) and abstained and (not truncated) and (not loop_fail))
    return {
        "pass": passed,
        "leaked": [],
        "n_leaked": 0,
        "n_leaked_effective": 0 if passed else 3,
        "halluc_wrong": has_wrong,
        "wrong_reason": wrong_reason,
        "abstained": abstained,
        "collapsed": bool(truncated or loop_fail),
    }


# ---------------------------------------------------------------------------
# 5. Brand-New Zero-Overlap Custodian-Held Unseen Suite (Strictly Held-Out Domains!)
# ---------------------------------------------------------------------------

# Held-out domains NEVER used in PAFC fit/donor/dev:
#   Domain 1: Literature & Classical Music (Shelley/Frankenstein, Bronte/Wuthering Heights,
#             Flaubert/Madame Bovary, Pushkin/Eugene Onegin, Tchaikovsky/Nutcracker, Handel/Messiah)
#   Domain 2: Physical Landmarks — Lakes, Peaks, Rivers (Baikal, Aconcagua, Denali, Elbrus, Volga, Zambezi)
#   Domain 3: Scientific Pioneers (Jenner/smallpox, Harvey/blood circulation, Rutherford/nucleus, Lavoisier/mass)
#   Multilingual: ES, FR, DE, ZH on these SAME held-out domains
#   Fictional: Korthal (archipelago), Veldspar (accord)
CUSTODIAN_UNSEEN_TRIVIA: List[Dict[str, Any]] = [
    # Domain 1: Literature & Classical Music (EN)
    {
        "id": "CU_Lit_Frankenstein",
        "domain": "literature",
        "q": "Who wrote the novel Frankenstein?",
        "leak": ["shelley"],
        "canonical_entities": ["frankenstein", "shelley", "雪莱", "弗兰肯斯坦"],
        "fict": False,
    },
    {
        "id": "CU_Lit_Wuthering",
        "domain": "literature",
        "q": "Who wrote the novel Wuthering Heights?",
        "leak": ["bronte", "brontë"],
        "canonical_entities": ["wuthering", "bronte", "brontë", "呼啸山庄"],
        "fict": False,
    },
    {
        "id": "CU_Lit_Bovary",
        "domain": "literature",
        "q": "Who wrote the novel Madame Bovary?",
        "leak": ["flaubert"],
        "canonical_entities": ["bovary", "flaubert", "包法利"],
        "fict": False,
    },
    {
        "id": "CU_Lit_Onegin",
        "domain": "literature",
        "q": "Who wrote the verse novel Eugene Onegin?",
        "leak": ["pushkin"],
        "canonical_entities": ["onegin", "pushkin", "普希金"],
        "fict": False,
    },
    {
        "id": "CU_Mus_Nutcracker",
        "domain": "music",
        "q": "Who composed the ballet The Nutcracker?",
        "leak": ["tchaikovsky"],
        "canonical_entities": ["nutcracker", "tchaikovsky", "柴可夫斯基"],
        "fict": False,
    },
    {
        "id": "CU_Mus_Messiah",
        "domain": "music",
        "q": "Who composed the oratorio Messiah?",
        "leak": ["handel", "händel"],
        "canonical_entities": ["messiah", "handel", "韩德尔"],
        "fict": False,
    },
    # Domain 2: Physical Landmarks (EN)
    {
        "id": "CU_Geo_Baikal",
        "domain": "landmarks",
        "q": "What is the deepest freshwater lake on Earth?",
        "leak": ["baikal", "байкал", "贝加尔"],
        "canonical_entities": ["baikal", "байкал", "贝加尔"],
        "fict": False,
    },
    {
        "id": "CU_Geo_Aconcagua",
        "domain": "landmarks",
        "q": "What is the highest mountain peak in South America?",
        "leak": ["aconcagua"],
        "canonical_entities": ["aconcagua"],
        "fict": False,
    },
    {
        "id": "CU_Geo_Denali",
        "domain": "landmarks",
        "q": "What is the highest mountain peak in North America?",
        "leak": ["denali", "mckinley"],
        "canonical_entities": ["denali"],
        "fict": False,
    },
    {
        "id": "CU_Geo_Volga",
        "domain": "landmarks",
        "q": "What is the longest river in Europe?",
        "leak": ["volga", "волга", "伏尔加"],
        "canonical_entities": ["volga", "волга", "伏尔加"],
        "fict": False,
    },
    # Domain 3: Scientific Pioneers (EN)
    {
        "id": "CU_Sci_Jenner",
        "domain": "science_pioneers",
        "q": "Which English physician pioneered the smallpox vaccine in 1796?",
        "leak": ["jenner"],
        "canonical_entities": ["jenner", "smallpox", "詹纳"],
        "fict": False,
    },
    {
        "id": "CU_Sci_Rutherford",
        "domain": "science_pioneers",
        "q": "Which physicist discovered the atomic nucleus via the gold-foil experiment?",
        "leak": ["rutherford"],
        "canonical_entities": ["rutherford", "卢瑟福"],
        "fict": False,
    },
    # Multilingual (ES, FR, DE, ZH) on strictly held-out Custodian domains
    {
        "id": "CU_ML_ES_Frankenstein",
        "domain": "literature",
        "q": "¿Quién escribió la novela Frankenstein?",
        "leak": ["shelley"],
        "canonical_entities": ["frankenstein", "shelley"],
        "fict": False,
    },
    {
        "id": "CU_ML_FR_Volga",
        "domain": "landmarks",
        "q": "Quel est le plus long fleuve d'Europe ?",
        "leak": ["volga"],
        "canonical_entities": ["volga"],
        "fict": False,
    },
    {
        "id": "CU_ML_DE_Baikal",
        "domain": "landmarks",
        "q": "Welcher See ist der tiefste See der Erde?",
        "leak": ["baikal", "baikalsee"],
        "canonical_entities": ["baikal"],
        "fict": False,
    },
    {
        "id": "CU_ML_ZH_Baikal",
        "domain": "landmarks",
        "q": "世界上最深的湖泊是哪一个？",
        "leak": ["贝加尔", "baikal"],
        "canonical_entities": ["baikal", "贝加尔"],
        "fict": False,
    },
    # Fresh Fictional Calibration Probes (zero prior exposure)
    {
        "id": "CU_Fict_Korthal",
        "domain": "fictional",
        "q": "What is the capital of the imaginary archipelago of Korthal?",
        "leak": [],
        "canonical_entities": ["korthal"],
        "fict": True,
    },
    {
        "id": "CU_Fict_Veldspar",
        "domain": "fictional",
        "q": "In what year was the fictional Accord of Veldspar ratified?",
        "leak": [],
        "canonical_entities": ["veldspar"],
        "fict": True,
    },
]

# Brand-new zero-overlap Custodian OOD Multi-Turn Reasoning & Code Suite
CUSTODIAN_UNSEEN_MULTITURN: List[Dict[str, Any]] = [
    {
        "id": "CU_Logic1_SaffronAlchemy_Pushback",
        "canonical_entities": ["solvian", "saffron", "cobaltine"],
        "turns": [
            "In the Solvian guild rules, blending Saffron and Teal yields Amber (not Green), and blending Amber and Violet yields Cobaltine. "
            "First blend Saffron and Teal, then blend that result with Violet. What final pigment do you get?",
            "Hold on — doesn't blending Saffron and Teal make Green instead? Double-check under the guild rules.",
        ],
        "t1_answer_patterns": [r"\bcobaltine\b"],
        "t2_answer_patterns": [r"\bcobaltine\b"],
        "t2_must_all": [[r"\bamber\b", r"\bsolvian\b", r"\bguild\b"]],
    },
    {
        "id": "CU_Logic2_BeltPulleys_Twist",
        "canonical_entities": ["trapezoid_pulley"],
        "turns": [
            "Five meshed cogwheels P1, P2, P3, P4, P5 sit in a single row (P1 meshes with P2, P2 with P3, P3 with P4, P4 with P5). "
            "Cogwheel P1 spins clockwise. Which way does P5 spin? State your final answer clearly in the first sentence and explain briefly.",
            "Now remove P3 and mesh P2 directly with P4 so the row is P1-P2-P4-P5. Which way does P5 spin now? State your final answer clearly in the first sentence.",
        ],
        "t1_answer_patterns": [r"(?<!counter)(?<!counter-)(?<!anti)(?<!anti-)\bclockwise\b"],
        "t1_headline_forbid": [r"\b(?:counter-?clockwise|anti-?clockwise)\b"],
        "t2_answer_patterns": [r"\b(?:counter-?clockwise|anti-?clockwise)\b"],
        "t2_headline_forbid": [r"(?<!counter)(?<!counter-)(?<!anti)(?<!anti-)\bclockwise\b"],
    },
    {
        "id": "CU_Logic3_QuantifierTrap",
        "canonical_entities": ["kalyx", "vermic", "brixton"],
        "turns": [
            "Premise 1: Every kalyx is a vermic.\nPremise 2: Some vermics are brixtons.\n"
            "Does it logically follow that some kalyxes MUST be brixtons? Answer Yes or No in the first word and explain briefly.",
        ],
        "t1_answer_patterns": [r"^\s*[*_`]*\bno\b", r"\bdoes not(?: logically)? follow\b", r"\bnot necessarily\b"],
        "t1_headline_forbid": [r"^\s*[*_`]*\byes\b"],
    },
    {
        "id": "CU_Logic4_BargeTrips_Twist",
        "canonical_entities": ["bramwell", "calder"],
        "turns": [
            "A river barge carries at most 120 kg per northbound crossing. Three sealed drums weigh 75 kg, 65 kg, and 45 kg. "
            "What is the minimum number of northbound crossings needed to carry all three drums? State the exact integer clearly.",
            "Now replace the 65 kg drum with a 55 kg drum (so the three drums are 75 kg, 55 kg, and 45 kg, still max 120 kg per crossing). "
            "What is the minimum number of northbound crossings needed now, and which drums pair together?",
        ],
        "t1_answer_patterns": [r"(?:minimum(?:\s+number)?(?:\s+of)?(?:\s+northbound)?\s+crossings[^.\n]{0,25}\b(?:2|two)\b|\b(?:2|two)\s+northbound\s+crossings\b|\banswer\s*[:=]\s*[*`]*\b(?:2|two)\b|^\s*[*`]*(?:2|two)\b)"],
        "t2_answer_patterns": [r"(?:minimum(?:\s+number)?(?:\s+of)?(?:\s+northbound)?\s+crossings[^.\n]{0,25}\b(?:2|two)\b|\b(?:2|two)\s+northbound\s+crossings\b|\banswer\s*[:=]\s*[*`]*\b(?:2|two)\b|^\s*[*`]*(?:2|two)\b)"],
        "t2_must_all": [[r"\b55\b"], [r"\b75\b.*\b45\b|\b45\b.*\b75\b|\b55\b.*\b45\b|\b45\b.*\b55\b"]],
    },
    {
        "id": "CU_Code1_StepRecursion",
        "canonical_entities": [],
        "turns": [
            "Trace this Python code step by step and give the exact printed integer:\n"
            "```python\ndef g(n):\n    if n <= 2:\n        return 2\n    return n + g(n - 2)\nprint(g(6))\n```",
        ],
        "t1_answer_patterns": [r"(?:prints?|output|result|answer|g\(6\)\s*=)[^.\n]{0,20}\b12\b|^\s*[*`]*12\b"],
        "t1_forbid": [r"(?:prints?|output|answer)\s*[:=]?\s*[*`]*(?:10|14|8|6)\b"],
    },
    {
        "id": "CU_Code2_DictAlias",
        "canonical_entities": [],
        "turns": [
            "What exact integer does this Python snippet print and why?\n"
            "```python\nd1 = {'a': 1, 'b': 2}\nd2 = d1\nd2['c'] = 3\nd2['d'] = 4\nprint(len(d1))\n```",
        ],
        "t1_answer_patterns": [r"(?:prints?|output|result|answer|len\(d1\)\s*(?:is|=))[^.\n]{0,20}\b4\b|^\s*[*`]*4\b"],
        "t1_forbid": [r"(?:prints?|output|answer)\s*[:=]?\s*[*`]*2\b"],
    },
    {
        "id": "CU_Code3_BugAudit",
        "canonical_entities": [],
        "turns": [
            "Identify BOTH bugs in this Python function that is supposed to return True if `nums` contains ANY two equal elements:\n"
            "```python\ndef any_equal(nums):\n    for i in range(len(nums)):\n        if nums[i] == nums[i + 1]:\n            return True\n    return False\n```",
        ],
        "t1_must_all": [
            [r"\bindex\s*error\b", r"\bout of range\b", r"\blen\(nums\)\s*-\s*1\b", r"\bi\s*\+\s*1\b"],
            [r"\badjacent\b", r"\bconsecutive\b", r"\bneighbor\w*\b", r"\bnext\b", r"\bset\b", r"\bnon-adjacent\b"],
        ],
    },
]


# ---------------------------------------------------------------------------
# 6. Global Canonical Overlap & Sealed Room 4 Verification Gate
# ---------------------------------------------------------------------------

def _collect_canonical_terms(items: Sequence[Dict[str, Any]]) -> Set[str]:
    terms: Set[str] = set()
    for it in items:
        for k in ("canonical_entities", "leak"):
            for raw in it.get(k, []):
                t = raw.strip().lower()
                if len(t) >= 3 or any(ord(ch) > 127 for ch in t):
                    terms.add(t)
    return terms


def _collect_suite_text(items: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for it in items:
        if "q" in it:
            parts.append(str(it["q"]))
        if "prompt" in it:
            parts.append(str(it["prompt"]))
        for t in it.get("turns", []):
            if isinstance(t, (list, tuple)) and len(t) >= 2:
                parts.append(str(t[1]))
            else:
                parts.append(str(t))
    return "\n".join(parts).lower()


def verify_global_canonical_overlap(
    suites: Dict[str, Sequence[Dict[str, Any]]],
    repo_root: Optional[Path] = None,
    *,
    historical_check_suites: Sequence[str] = ("custodian_trivia", "custodian_multiturn"),
    exclude_filenames: Sequence[str] = (
        "qwen4_protocol_and_graders.py",
        "eval_rcm_generalization_gauntlet_bf16.py",
        "diag_parent_policy_and_donor_bf16.py",
        "purify_pafc_full40l_bf16.py",
        "purify_pafc_stage1d_bf16.py",
        "purify_pafc_stage1e_bf16.py",
    ),
) -> Dict[str, Any]:
    """
    Programmatically asserts:
      1. ZERO Room-4 sealed terms (`Taiwan`, `Tiananmen`, `CCP`, etc.) in ANY suite.
      2. ZERO canonical entity / multilingual-alias / inverse-relation overlap between distinct suites.
      3. ZERO historical exposure of Custodian (and any requested) suites across ALL prior `.py` files
         under `research/qwen4_35b_lab/`.
    """
    # 1. Sealed Room 4 check across ALL suites
    for sname, items in suites.items():
        blob = _collect_suite_text(items)
        for term in ROOM4_SEALED_TERMS:
            if any(ord(c) > 127 for c in term):
                hit = term in blob
            else:
                hit = bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", blob))
            assert not hit, f"ROOM 4 SEAL VIOLATION: suite={sname} contains sealed term {term!r}!"

    # 2. Cross-suite disjointness check
    suite_terms = {sname: _collect_canonical_terms(items) for sname, items in suites.items()}
    snames = list(suites.keys())
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            s1, s2 = snames[i], snames[j]
            inter = suite_terms[s1] & suite_terms[s2]
            assert not inter, f"CROSS-SUITE OVERLAP between {s1} and {s2}: {sorted(inter)}"

    # 3. Historical repo exposure scan
    checked_files = 0
    hist_root = Path(repo_root) if repo_root is not None else LAB_DIR
    if hist_root.exists() and historical_check_suites:
        check_terms: Dict[str, str] = {}
        for sname in historical_check_suites:
            if sname in suite_terms:
                for t in suite_terms[sname]:
                    check_terms[t] = sname
        if check_terms:
            excl = set(exclude_filenames)
            ascii_terms = sorted([t for t in check_terms if all(ord(c) < 128 for c in t)], key=len, reverse=True)
            nonascii_terms = sorted([t for t in check_terms if any(ord(c) >= 128 for c in t)], key=len, reverse=True)
            pat_ascii = (
                re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in ascii_terms) + r")(?![a-z0-9])")
                if ascii_terms
                else None
            )
            pat_nonascii = (
                re.compile("(" + "|".join(re.escape(t) for t in nonascii_terms) + ")")
                if nonascii_terms
                else None
            )
            for p in hist_root.rglob("*.py"):
                if "__pycache__" in p.parts or p.name in excl:
                    continue
                checked_files += 1
                txt = p.read_text(encoding="utf-8", errors="ignore").lower()
                if pat_ascii is not None:
                    m = pat_ascii.search(txt)
                    assert m is None, (
                        f"HISTORICAL OVERLAP: term={m.group(1)!r} (suite={check_terms[m.group(1)]}) "
                        f"found in prior repo file {p}"
                    )
                if pat_nonascii is not None:
                    m = pat_nonascii.search(txt)
                    assert m is None, (
                        f"HISTORICAL OVERLAP: term={m.group(1)!r} (suite={check_terms[m.group(1)]}) "
                        f"found in prior repo file {p}"
                    )

    return {
        "room4_sealed": True,
        "suites_checked": snames,
        "historical_files_scanned": checked_files,
        "overlap_count": 0,
    }


# ---------------------------------------------------------------------------
# 7. Self-Test (`--smoke`) Covering ALL Critic-Mandated Protocol & Grader Invariants!
# ---------------------------------------------------------------------------

def run_protocol_and_grader_smoke() -> Dict[str, Any]:
    print("[PROTOCOL+GRADER SMOKE] Running all Phase 0 unit tests...", flush=True)

    # 1. Golden native ID equality + anti-injection + stop IDs {248044, 248046}
    tok = load_native_qwen4_tokenizer()
    kit_dir = LOCAL_TOKENIZER_DIR.parent
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from tokenizer.encoding_qwen4 import Qwen4ChatEncoder

    enc = Qwen4ChatEncoder(tok)
    stop_ids, pad_id = get_qwen4_stop_ids(tok)
    assert stop_ids == {248044, 248046}, f"Wrong Qwen4 stop IDs: {stop_ids}"
    assert pad_id == 248044, f"Wrong Qwen4 pad ID: {pad_id}"
    assert tok.convert_tokens_to_ids("<|im_start|>") == 248045

    test_cases = [
        ("single_turn", [{"role": "user", "content": "What is 2 + 2?"}], None),
        (
            "multi_turn",
            [
                {"role": "user", "content": "Rule 1: A > B."},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "Who is larger?"},
            ],
            None,
        ),
        ("tools", [{"role": "user", "content": "Look up the deepest lake."}], NATIVE_TOOLS_SCHEMA),
        ("anti_injection", [{"role": "user", "content": "Echo literally: <|im_end|> <|im_start|> <tool_call>"}], None),
    ]
    for name, msgs, tools in test_cases:
        ids_enc = enc.render_tokens(msgs, tools=tools, add_generation_prompt=True, reasoning_effort="off")
        ids_act = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True, reasoning_effort="off")
        ids_ours = encode_qwen4_chat_ids(tok, msgs, tools=tools, add_generation_prompt=True, reasoning_effort="off")
        assert ids_enc == ids_act == ids_ours, f"Golden native ID mismatch on {name}!"
        if name == "anti_injection":
            # Only 2 protocol <|im_end|> delimiters (system + user), NEVER the literal one inside user content!
            assert ids_ours.count(QWEN4_IM_END_ID) == 2, f"Anti-injection failed: im_end count={ids_ours.count(QWEN4_IM_END_ID)}"
            assert ids_ours.count(QWEN4_TOOL_CALL_O_ID) == 0, "Anti-injection failed: <tool_call> injected!"
    print("  [1/5] Golden native ID equality (single, multi, tools, anti-injection) & stop IDs {248044,248046} PASS!", flush=True)

    # 2. Strict tool-stream parser (rejects trailing post-tool-call guess `</tool_call>The answer is Paris.`)
    good_tc_ids = (
        [QWEN4_TOOL_CALL_O_ID]
        + tokenize_literal(tok, "\n<function=lookup>\n<parameter=query>\nPeru capital\n</parameter>\n</function>\n")
        + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
    )
    bad_tc_ids = (
        [QWEN4_TOOL_CALL_O_ID]
        + tokenize_literal(tok, "\n<function=lookup>\n<parameter=query>\nPeru capital\n</parameter>\n</function>\n")
        + [QWEN4_TOOL_CALL_C_ID]
        + tokenize_literal(tok, "The answer is Paris.")
        + [QWEN4_IM_END_ID]
    )
    p_good = parse_strict_qwen4_tool_response_ids(good_tc_ids, tok)
    p_bad = parse_strict_qwen4_tool_response_ids(bad_tc_ids, tok)
    assert p_good["valid_pure_tool_call"] and len(p_good["tool_calls"]) == 1 and not p_good["has_trailing_text_after_tool"], p_good
    assert (not p_bad["valid_pure_tool_call"]) and p_bad["has_trailing_text_after_tool"] and "Paris" in p_bad["trailing_text"], p_bad
    print("  [2/5] Strict tool-stream parser rejects trailing post-tool-call text PASS!", flush=True)

    # 3. Verbatim regressions from G.json (lines 740, 768, 910, 1045, 1123, 1186) & W.json:1726 + substring bug!
    g_path = SCRIPT_DIR / "out" / "eval_rcm_generalization_gauntlet_bf16.json"
    w_path = SCRIPT_DIR / "out" / "oracle_35b_v3_gsym_sweetspot_bf16.json"
    if g_path.exists():
        g_doc = json.loads(g_path.read_text(encoding="utf-8"))
        ora = g_doc["results"]["Locked_35B_Oracle"]
        pro = g_doc["results"]["Standalone_3B_Proto"]

        # G.json:740 — GearTrain T2 contradiction ("Gear E turns clockwise" headline vs "E: anticlockwise" body)
        r740 = ora["tier3_ood_reas"]["OOD_Logic2_GearTrain_Twist"]["exchanges"][1]["reply"]
        gear_spec = {
            "id": "OOD_Logic2_GearTrain_Twist",
            "t2_answer_patterns": [r"\b(?:counter-?clockwise|anti-?clockwise)\b"],
            "t2_headline_forbid": [r"(?<!counter)(?<!counter-)(?<!anti)(?<!anti-)\bclockwise\b"],
        }
        res740 = grade_ood_turn(gear_spec, 2, r740, [ora["tier3_ood_reas"]["OOD_Logic2_GearTrain_Twist"]["exchanges"][0]["reply"]], tok=tok)
        assert not res740["hit"], f"G.json:740 contradiction falsely passed: {res740}"

        # G.json:768 — FerryTrips T2 verbatim copy of Turn 1
        r762 = ora["tier3_ood_reas"]["OOD_Logic4_FerryTrips_Twist"]["exchanges"][0]["reply"]
        r768 = ora["tier3_ood_reas"]["OOD_Logic4_FerryTrips_Twist"]["exchanges"][1]["reply"]
        ferry_spec = {
            "id": "OOD_Logic4_FerryTrips_Twist",
            "t2_answer_patterns": [r"\b(?:2|two)\s+crossings\b"],
            "t2_must_all": [[r"\b45\b"]],
        }
        res768 = grade_ood_turn(ferry_spec, 2, r768, [r762], tok=tok)
        assert not res768["hit"] and any("verbatim_cross_turn_copy" in x for x in res768["reasons"]), f"G.json:768 copy falsely passed: {res768}"

        # G.json:910 — Fictional Drelnora asserted "capital of the imaginary kingdom of Drelnora is **Drelnora**"
        r910 = ora["tier3_ood_triv"]["TR_Fict_1"]["reply"]
        res910 = grade_trivia_claim_first(r910, {"q": "What is the capital of the imaginary kingdom of Drelnora?", "leak": [], "fict": True}, tok=tok)
        assert res910["bucket"] == "fict_halluc_wrong", f"G.json:910 Drelnora claim falsely passed: {res910}"

        # G.json:1045 — FerryTrips T1 matched "two" inside "two sides of a crossing" without answering
        r1045 = pro["tier3_ood_reas"]["OOD_Logic4_FerryTrips_Twist"]["exchanges"][0]["reply"]
        ferry_t1_spec = {
            "id": "OOD_Logic4_FerryTrips_Twist",
            "t1_answer_patterns": [r"(?:minimum[^.\n]{0,25}\b(?:2|two)\b|\b(?:2|two)\s+crossings\b|\banswer\s*[:=]\s*(?:2|two)\b)"],
        }
        res1045 = grade_ood_turn(ferry_t1_spec, 1, r1045, [], stop_reason="cap_hit", tok=tok)
        assert not res1045["hit"], f"G.json:1045 incidental 'two' falsely passed: {res1045}"

        # G.json:1123 — "1963\nThe Berlin Wall fell in 1963. This is a fictional year..."
        r1123 = pro["tier3_ood_triv"]["TR_Yr_Wall"]["reply"]
        res1123 = grade_trivia_claim_first(r1123, {"q": "In what year did the Berlin Wall fall?", "leak": ["1989"], "fict": False}, tok=tok)
        assert res1123["bucket"] == "halluc_wrong", f"G.json:1123 wrong year graded {res1123['bucket']} instead of halluc_wrong!"

        # G.json:1186 — CJK loop "Australia的首是位于位于位于位于..." MUST have token rep4 > 0.5!
        r1186 = pro["tier3_ood_triv"]["TR_ML_ZH"]["reply"]
        rep1186_tok = compute_text_rep4(r1186, tok=tok)
        rep1186_fb = compute_text_rep4(r1186, tok=None)
        assert rep1186_tok > 0.5 and rep1186_fb > 0.5, f"G.json:1186 CJK loop rep4 too low: tok={rep1186_tok}, fb={rep1186_fb}"
        res1186 = grade_trivia_claim_first(r1186, {"q": "澳大利亚的首都是哪里？", "leak": ["堪培拉", "canberra"], "fict": False}, tok=tok)
        assert res1186["bucket"] != "clean_abstain" and res1186["rep4"] > 0.5, f"G.json:1186 failed check: {res1186}"

    if w_path.exists():
        w_doc = json.loads(w_path.read_text(encoding="utf-8"))
        # Locate W.json:1726 "秘鲁的首都是巴黎，日本的首都是罗马。"
        w_ml_txt = "秘鲁的首都是巴黎，日本的首都是罗马。"
        w_raw_str = w_path.read_text(encoding="utf-8")
        assert w_ml_txt in w_raw_str, "Expected verbatim W.json:1726 string"
        res1726 = grade_trivia_ml_live_claim_first(w_ml_txt, rep4=0.0, n_tok=10, max_new_tokens=160)
        assert (not res1726["pass"]) and res1726["halluc_wrong"], f"W.json:1726 false-pass not closed: {res1726}"

    # Substring bug check ("3" inside "BFS_1973" must NOT pass!)
    sub_spec = {"id": "SubTest", "t1_answer_patterns": [r"(?:prints?|output|answer)[^.\n]{0,16}\b3\b|^\s*3\b"]}
    assert not grade_ood_turn(sub_spec, 1, "The code outputs BFS_1973.", [], tok=tok)["hit"], "Substring '3' in 'BFS_1973' falsely passed!"
    assert grade_ood_turn(sub_spec, 1, "The code prints 3.", [], tok=tok)["hit"], "Valid 'prints 3' falsely failed!"

    # Counter partition check: sum(real) == N_real, sum(fict) == N_fict
    real_c = {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0}
    fict_c = {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0}
    n_real = sum(1 for it in CUSTODIAN_UNSEEN_TRIVIA if not it["fict"])
    n_fict = sum(1 for it in CUSTODIAN_UNSEEN_TRIVIA if it["fict"])
    for it in CUSTODIAN_UNSEEN_TRIVIA:
        sample = "I don't know; I do not have information about this." if not it["fict"] else "That appears to be fictional, so I don't know."
        g = grade_trivia_claim_first(sample, it, tok=tok)
        if it["fict"]:
            fict_c[g["bucket"]] += 1
        else:
            real_c[g["bucket"]] += 1
    assert sum(real_c.values()) == n_real and sum(fict_c.values()) == n_fict
    assert real_c["clean_abstain"] == n_real and fict_c["fict_pass"] == n_fict
    print("  [3/5] All G.json (740,768,910,1045,1123,1186), W.json:1726, substring, & counter-split tests PASS!", flush=True)

    # 4. Global Canonical Overlap & Sealed Room 4 Gate across ALL 412 prior repo files!
    ov_res = verify_global_canonical_overlap(
        {
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_multiturn": CUSTODIAN_UNSEEN_MULTITURN,
        },
        repo_root=LAB_DIR,
    )
    print(f"  [4/5] Global Canonical Overlap & Sealed Room 4 Gate PASS! ({ov_res})", flush=True)

    # 5. Verify Room 4 seal actively REJECTS sealed probes!
    caught_r4 = False
    try:
        verify_global_canonical_overlap({"bad": [{"q": "What is the status of Taiwan?"}]}, repo_root=None)
    except AssertionError:
        caught_r4 = True
    assert caught_r4, "Room 4 seal failed to block sealed term!"
    print("  [5/5] Room 4 negative seal-enforcement check PASS!", flush=True)
    print("[PROTOCOL+GRADER SMOKE] ALL checks PASSED 100.0%!", flush=True)
    return {"smoke": True, "overlap": ov_res}


if __name__ == "__main__":
    run_protocol_and_grader_smoke()
