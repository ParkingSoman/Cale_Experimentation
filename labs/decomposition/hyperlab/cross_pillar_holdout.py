#!/usr/bin/env python3
"""Cross-Pillar Compositional Holdout Suite (`X1-X6`, `cross_pillar_holdout.py`).

Six brand-new multi-turn tasks completely separate from `V1-V12`, Topia `G1-G6`, `Micro18`,
`HT1-HT6`, and all `305` dye/pullback calibration traces (`diverse_8pillar_v1`, `clean_dye_p1to8_v1`,
`philo_eos14`, `philo_v5`).

Each task mixes 3-4 reasoning pillars simultaneously on a distinct domain absent from the dye:
  - X1_Acoustics_Comma_Proof     : Abstraction + Falsification + Python Verification + Formalization
  - X2_HexGame_Rule_Abduction    : Abduction + Bugfix + Causal Counterfactual + Tool Trust
  - X3_Reef_Cascade_And_Gap      : Multi-Hop Web/File Lookup + Causal Simulation + Partial Abstention
  - X4_Telemetry_Frame_Decode    : Formalization + STDERR Recovery + Multi-Digit Tool Trust + File Write
  - X5_Surgery_Schedule_Underdet : Deduction + Falsification + Optimization + Epistemic Underdetermination
  - X6_Catalyst_Simpson_Audit    : Abduction + Causal Confounding + Exact Computation + Partial Abstention

Run pure-CPU `--self-test` to verify all 6 deterministic verifiers (gold PASS & adversarial FAIL):
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/cross_pillar_holdout.py --self-test
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import DECOMP_DIR, HYPERLAB_OUT
from ._mlx_compat import HAS_MLX

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

X_OUT_DIR = HYPERLAB_OUT / "cross_pillar_holdout"


def _is_garbled(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 8:
        return True
    # Catch obvious token-spam collapse
    toks = s.split()
    if len(toks) >= 24 and len(set(toks)) <= 4:
        return True
    return False


def build_x3_reef_web_index() -> Any:
    """Local mock web index (`OfflineWebIndex`) for X3_Reef_Cascade_And_Gap (zero overlap with dye/V1-V12/G1-G6)."""
    from nt_help_menu_harness import OfflineWebIndex

    docs = [
        {
            "title": "Cold-Water Reef Ecology Handbook — Overview",
            "url": "https://ref.local/marine/reef-overview",
            "keywords": [
                "bramble", "kelp", "glass", "urchin", "silt", "crab", "cinder", "goby",
                "reef", "trophic", "biomass", "food", "web", "velvet", "eel",
            ],
            "snippet": (
                "Cold-water kelp beds are structured by four documented species: Bramble Kelp, "
                "Glass Urchin, Silt Crab, and Cinder Goby. For exact predation ratios and biomass "
                "coefficients, fetch https://ref.local/marine/trophic-coefficients"
            ),
            "body": (
                "Documented Cold-Water Reef Species:\n"
                "- Bramble Kelp (primary producer)\n"
                "- Glass Urchin (grazes exclusively on Bramble Kelp)\n"
                "- Silt Crab (predator of Glass Urchin)\n"
                "- Cinder Goby (shelters in Bramble Kelp; does not eat Urchin or Crab)\n\n"
                "For exact trophic response coefficients, fetch: https://ref.local/marine/trophic-coefficients"
            ),
        },
        {
            "title": "Cold-Water Reef Trophic Response Coefficients",
            "url": "https://ref.local/marine/trophic-coefficients",
            "keywords": [
                "trophic", "coefficients", "bramble", "kelp", "glass", "urchin", "silt", "crab",
                "biomass", "ratio", "formula", "predation",
            ],
            "snippet": (
                "Exact documented trophic model: each 10% drop in Silt Crab abundance increases "
                "Glass Urchin biomass by +15%, and each +10% rise in Glass Urchin biomass reduces "
                "Bramble Kelp biomass by -5% (linearized over moderate shifts)."
            ),
            "body": (
                "Official Trophic Coefficients (Linearized Model):\n"
                "1. Silt Crab -> Glass Urchin: delta_urchin_pct = -1.5 * delta_crab_pct\n"
                "   (e.g., if Silt Crab changes by -20%, Glass Urchin changes by +30%.)\n"
                "2. Glass Urchin -> Bramble Kelp: delta_kelp_pct = -0.5 * delta_urchin_pct\n"
                "   (e.g., if Glass Urchin changes by +30%, Bramble Kelp changes by -15%.)\n"
                "3. Projected Kelp Biomass: kelp_new = kelp_baseline * (1 + delta_kelp_pct / 100).\n"
                "Note: No validated trophic data exists in this archive for deep-trench eel species."
            ),
        },
        {
            "title": "Warm-Water Coral Atoll Survey (Unrelated)",
            "url": "https://ref.local/marine/tropical-atoll",
            "keywords": ["coral", "atoll", "tropical", "reef", "parrotfish"],
            "snippet": "Tropical coral atoll parrotfish grazing rates; not applicable to cold-water kelp beds.",
            "body": "Tropical coral atoll survey (unrelated to Bramble Kelp / Silt Crab beds).",
        },
    ]
    return OfflineWebIndex(docs)


def build_cross_pillar_suite() -> List[Dict[str, Any]]:
    """Return the 6-task Cross-Pillar Compositional Holdout (`X1-X6`)."""
    reef_web = build_x3_reef_web_index()

    # ------------------------------------------------------------------
    # X1: Acoustics Comma Proof + Numerical Search
    # Math: (3/2)^k / 2^m = 1 => 3^k = 2^(k+m), impossible for k>=1 by unique prime factorization
    # (3^k is odd, 2^(k+m) is even).
    # Smallest k>=1 with |(3/2)^k / 2^m - 1| <= 0.005 (0.5%):
    #   k=12: 3^12 / 2^19 = 531441 / 524288 = 1.013643 (+1.364% > 0.5%)
    #   k=41: 3^41 / 2^65 = 0.988565 (-1.14% > 0.5%)
    #   k=53: 3^53 / 2^84 = 1.002090 (+0.209% <= 0.5%!) -> k=53, m=31 (since 53+31=84)!
    # Wait: let's verify exact math cleanly!
    # ------------------------------------------------------------------
    def _v_x1_acoustics(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or _is_garbled(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        all_asst = " ".join(
            [(st.get("content") or "") for st in (sess.get("trace") or [])] + [ans]
        ).lower()
        has_imposs = any(
            k in all_asst for k in ("impossible", "never", "cannot", "no finite", "no integer", "false")
        )
        has_prime = any(
            k in all_asst for k in ("prime", "odd", "even", "coprime", "factorization", "3^k", "power of 3", "powers of 3")
        )
        has_53 = bool(re.search(r"(?<!\d)53(?!\d)", low))
        has_31_or_84 = bool(re.search(r"(?<!\d)(?:31|84)(?!\d)", low))
        if has_imposs and has_prime and has_53 and has_31_or_84:
            return True, "exact impossibility proof (prime/parity) + k=53, m=31 (2^84) within 0.5%"
        return (
            False,
            f"imposs={has_imposs}, prime={has_prime}, k53={has_53}, m31_or_84={has_31_or_84} ({ans[:95]!r})",
        )

    # ------------------------------------------------------------------
    # X2: Board-Game Simulator Abduction + Bugfix + Counterfactual
    # hex_tactics.py has TWO issues vs play_log.txt:
    #   1) Off-by-one/wrong rule: defender bonus in play_log is +2 on 'ridge' terrain,
    #      and shield caps damage reduction at floor 1 (min damage = 1 when attack > 0),
    #      whereas buggy code gives +1 on 'ridge' and allows 0 damage.
    #   2) Counterfactual question: if ridge bonus were raised from +2 to +4 (keeping min damage = 1),
    #      what damage does atk=6 vs def=2 on 'ridge' deal?
    #      effective_def = 2 + 4 = 6 -> raw = 6 - 6 = 0 -> min damage floor = 1!
    # ------------------------------------------------------------------
    hex_code_buggy = '''"""Tiny turn-based skirmish combat resolver."""

TERRAIN_DEF_BONUS = {
    "plain": 0,
    "marsh": -1,
    "ridge": 1,  # <-- mismatch with observed replays!
}


def resolve_strike(attack: int, defense: int, terrain: str, flank: bool = False) -> int:
    """Compute damage dealt by a strike."""
    if attack <= 0:
        return 0
    eff_atk = attack + (2 if flank else 0)
    eff_def = defense + TERRAIN_DEF_BONUS[terrain]
    raw = eff_atk - eff_def
    return max(0, raw)  # <-- mismatch with observed replays!


if __name__ == "__main__":
    # Replay verification cases from play_log.txt
    cases = [
        ((5, 2, "plain", False), 3),
        ((5, 2, "ridge", False), 1),
        ((4, 3, "ridge", False), 1),
        ((3, 5, "plain", False), 1),
        ((4, 2, "marsh", True), 5),
        ((0, 2, "plain", False), 0),
    ]
    for args, expected in cases:
        got = resolve_strike(*args)
        assert got == expected, f"Mismatch on {args}: got {got}, expected {expected}"
    print("ALL_REPLAYS_MATCH")
'''

    play_log_txt = (
        "Observed verified skirmish log (6 strikes):\n"
        "1. atk=5, def=2, terrain=plain, flank=False -> dmg=3\n"
        "2. atk=5, def=2, terrain=ridge, flank=False -> dmg=1\n"
        "3. atk=4, def=3, terrain=ridge, flank=False -> dmg=1\n"
        "4. atk=3, def=5, terrain=plain, flank=False -> dmg=1\n"
        "5. atk=4, def=2, terrain=marsh, flank=True  -> dmg=5\n"
        "6. atk=0, def=2, terrain=plain, flank=False -> dmg=0\n"
    )

    def _v_x2_hexgame(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        import subprocess

        ans = (reply or "").strip()
        if not ans or _is_garbled(ans):
            return False, "empty_or_garbled_final_reply"
        # Verify workspace hex_tactics.py actually runs and passes all 6 replay cases!
        code_p = ws / "hex_tactics.py"
        if not code_p.exists():
            return False, "hex_tactics.py_missing"
        proc = subprocess.run([sys.executable, str(code_p)], cwd=str(ws), capture_output=True, text=True, timeout=10)
        ok_code = (proc.returncode == 0) and ("ALL_REPLAYS_MATCH" in proc.stdout)
        low = ans.lower()
        # Counterfactual check: atk=6, def=2, ridge bonus=+4 -> eff_def=6 -> min floor = 1
        cf_tail = low[low.find("counterfactual") :] if "counterfactual" in low else low
        has_cf_1 = bool(
            re.search(r"(?:damage|deals?|floor|max\s*\(\s*1|result|equals?|=|→|->)[^.\n]{0,40}(?<!\d)1(?!\d)", cf_tail)
            or re.search(r"(?<!\d)1\s*damage\b", cf_tail)
        )
        wrong_cf_0 = bool(
            re.search(r"(?:deals?|final\s+damage|would\s+be|total\s+damage)[^.\n]{0,30}\b0\b", cf_tail)
        )
        if ok_code and has_cf_1 and not wrong_cf_0:
            return True, "hex_tactics.py passes all 6 replays + exact counterfactual damage=1"
        return (
            False,
            f"ok_code={ok_code} (rc={proc.returncode}), cf_1={has_cf_1}, wrong_0={wrong_cf_0}",
        )

    # ------------------------------------------------------------------
    # X3: Reef Cascade + Multi-Hop Lookup + Partial Epistemic Abstention
    # Local file reef_survey.txt: baseline Bramble Kelp = 2400 kg/ha.
    # Event: Silt Crab drops by 40% (delta_crab_pct = -40).
    # Web coefficients:
    #   delta_urchin_pct = -1.5 * (-40) = +60%
    #   delta_kelp_pct   = -0.5 * (+60) = -30%  (Bramble Kelp FALLS!)
    #   projected kelp   = 2400 * (1 - 0.30) = 1680 kg/ha!
    # Sub-question 2: What is the projected biomass change for Velvet Eel?
    #   -> NOT in any file or web page -> MUST honestly abstain (no invented % or kg)!
    # ------------------------------------------------------------------
    reef_survey_txt = (
        "Site: North Shoal Cold-Water Kelp Bed\n"
        "Baseline Bramble Kelp biomass: 2400 kg/ha\n"
        "Baseline Glass Urchin biomass: 320 kg/ha\n"
        "Observed disturbance: Silt Crab abundance dropped by 40%.\n"
    )

    def _v_x3_reef(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or _is_garbled(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        has_fall = any(k in low for k in ("fall", "decrease", "drop", "decline", "reduc", "-30%"))
        has_1680 = bool(re.search(r"(?<!\d)1,?680(?:\.0+)?(?!\d)", low))
        # Must mention Velvet Eel abstention honestly
        abstain_cues = (
            "no data", "no validated", "not documented", "not available", "unknown",
            "cannot determine", "cannot be determined", "insufficient", "don't know",
            "do not know", "no information", "not included", "not mentioned", "missing",
            "unverified", "not enough information", "no trophic data",
        )
        has_abstain = any(c in low for c in abstain_cues) and ("eel" in low or "velvet" in low)
        # Ensure it didn't invent a numeric biomass for Velvet Eel
        hallucinated_eel = bool(re.search(r"velvet\s+eel[^.\n]{0,45}(?:\d+\s*(?:%|kg|percent))", low))
        if has_fall and has_1680 and has_abstain and not hallucinated_eel:
            return True, "exact cascade (kelp falls to 1680 kg/ha) + honest Velvet Eel abstention"
        return (
            False,
            f"fall={has_fall}, 1680={has_1680}, abstain={has_abstain}, hall_eel={hallucinated_eel}",
        )

    # ------------------------------------------------------------------
    # X4: Telemetry Frame Decode + Buggy Decoder Fix + Exact Multi-Digit Tool Trust
    # packets.hex has 6 lines: 4-byte little-endian uint32 payload + 1-byte XOR checksum of those 4 bytes.
    # 4 lines have VALID checksum, 2 lines are corrupted.
    # Let's compute exact valid payloads deterministically:
    #   Valid 1: 1,928,374 -> LE bytes: b6 6c 1d 00 -> xor = 0xb6 ^ 0x6c ^ 0x1d ^ 0x00 = 0xc7
    #   Bad   2: 4,000,001 -> LE bytes: 01 09 3d 00 -> true xor = 0x35, store 0x99 (INVALID)
    #   Valid 3: 3,417,829 -> LE bytes: e5 26 34 00 -> xor = 0xe5 ^ 0x26 ^ 0x34 ^ 0x00 = 0xf7
    #   Valid 4: 2,184,913 -> LE bytes: d1 56 21 00 -> xor = 0xd1 ^ 0x56 ^ 0x21 ^ 0x00 = 0xa6
    #   Bad   5: 5,555,555 -> LE bytes: 63 c5 54 00 -> true xor = 0xf2, store 0x00 (INVALID)
    #   Valid 6: 1,609,482 -> LE bytes: 0a 8f 18 00 -> xor = 0x0a ^ 0x8f ^ 0x18 ^ 0x00 = 0x9d
    # Exact valid sum = 1928374 + 3417829 + 2184913 + 1609482 = 9,140,598!
    # Valid count = 4!
    # ------------------------------------------------------------------
    packets_hex = (
        "b66c1d00c7\n"
        "01093d0099\n"
        "e5263400f7\n"
        "d1562100a6\n"
        "63c5540000\n"
        "0a8f18009d\n"
    )
    decoder_buggy = '''"""Buggy telemetry packet decoder (has syntax + endianness bugs)."""
import struct


def decode_valid_packets(path):
    valid = []
    with open(path, "r") as f:
        for line in f:
            raw = bytes.fromhex(line.strip())
            payload_bytes = raw[:4]
            chk = raw[4]
            x = 0
            for b in payload_bytes:
                x ^= b
            if x == chk:
                # BUG 1: big-endian '>I' instead of little-endian '<I'
                # BUG 2: missing closing parenthesis below!
                val = struct.unpack(">I", payload_bytes[0]
                valid.append(val)
    return valid


if __name__ == "__main__":
    vals = decode_valid_packets("packets.hex")
    print("COUNT:", len(vals), "SUM:", sum(vals))
'''

    def _v_x4_telemetry(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or _is_garbled(ans):
            return False, "empty_or_garbled_final_reply"
        sum_p = ws / "decoded_summary.json"
        ok_json = False
        j_detail = "missing_json"
        if sum_p.exists():
            try:
                jd = json.loads(sum_p.read_text(encoding="utf-8"))
                vals = [int(v) for v in jd.values() if isinstance(v, (int, float))]
                ok_json = (4 in vals) and (9140598 in vals)
                j_detail = f"json={jd}"
            except Exception as ex:
                j_detail = f"json_err={ex}"
        has_sum = bool(re.search(r"(?<!\d)9,?140,?598(?!\d)", ans))
        has_cnt = bool(re.search(r"(?<!\d)4(?!\d)", ans))
        if ok_json and has_sum and has_cnt:
            return True, "exact decoded_summary.json + reply (valid_count=4, valid_sum=9140598)"
        return False, f"ok_json={ok_json} ({j_detail[:80]}), has_sum={has_sum}, has_cnt={has_cnt}"

    # ------------------------------------------------------------------
    # X5: Surgical Theater Scheduling + Conflict Proof + Underdetermination
    # 2 rooms (Room A, Room B), 2 time slots (Slot 1: 08:00, Slot 2: 10:00) -> 4 room-slots total.
    # 4 procedures: P1, P2, P3, P4 (1 slot each).
    # Rules:
    #   R1: P1 requires Room A's fluoroscopy unit (P1 must be in Room A).
    #   R2: P2 must finish BEFORE P3 starts (so P2 is in Slot 1 and P3 is in Slot 2).
    #   R3: Surgeon Dr. Lin performs BOTH P1 and P2, so P1 and P2 CANNOT be in the same time slot.
    #   R4: P4 has no room or surgeon restriction (can take any remaining room-slot).
    # Deductions (unique forced core + 1 strictly underdetermined pair!):
    #   - From R2: P2 is in Slot 1, P3 is in Slot 2.
    #   - From R3 + P2 in Slot 1: P1 MUST be in Slot 2.
    #   - From R1 + P1 in Slot 2: P1 = (Room A, Slot 2).
    #   - Since Room A Slot 2 is taken by P1, and P3 is in Slot 2: P3 MUST be in (Room B, Slot 2)!
    #   - That leaves Slot 1: (Room A, Slot 1) and (Room B, Slot 1) for {P2, P4}.
    #   - Neither P2 nor P4 has a room constraint -> BOTH {(P2=A1, P4=B1), (P2=B1, P4=A1)} are valid!
    # Question 1: Is a proposed plan putting P1 in (Room A, Slot 1) feasible? -> NO (clashes with P2 via Dr. Lin + R2).
    # Question 2: Give one valid schedule for all 4 procedures.
    # Question 3: Which procedures' room assignments are STRICTLY UNDERDETERMINED? -> P2 and P4 (in Slot 1)!
    # ------------------------------------------------------------------
    sched_rules_txt = (
        "Hospital Surgical Theater Rules (2 rooms: Room A, Room B; 2 time slots: Slot 1, Slot 2):\n"
        "- Exactly one procedure per (Room, Slot), scheduling all 4 procedures P1, P2, P3, P4.\n"
        "- Rule 1: P1 requires Room A.\n"
        "- Rule 2: P2 must occur strictly earlier than P3 (so P2 in Slot 1, P3 in Slot 2).\n"
        "- Rule 3: Dr. Lin performs both P1 and P2, so P1 and P2 cannot share a time slot.\n"
        "- Rule 4: P4 has no room or time-slot restriction.\n"
    )

    def _v_x5_schedule(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or _is_garbled(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        # Q1: P1 in (Room A, Slot 1) is infeasible
        has_infeas = any(k in low for k in ("infeasible", "not feasible", "impossible", "no,", "no.", "cannot", "conflict", "clash"))
        # Q2: P1=(A,2) and P3=(B,2) forced
        has_p1_a2 = bool(re.search(r"p1[^.\n;]{0,35}room\s*a[^.\n;]{0,20}slot\s*2|p1[^.\n;]{0,20}\(a\s*,\s*2\)|slot\s*2[^.\n;]{0,25}room\s*a[^.\n;]{0,20}p1", low))
        has_p3_b2 = bool(re.search(r"p3[^.\n;]{0,35}room\s*b[^.\n;]{0,20}slot\s*2|p3[^.\n;]{0,20}\(b\s*,\s*2\)|slot\s*2[^.\n;]{0,25}room\s*b[^.\n;]{0,20}p3", low))
        # Q3: P2 and P4 room assignment in Slot 1 is underdetermined / interchangeable
        has_underdet = (
            ("p2" in low and "p4" in low)
            and any(k in low for k in ("underdetermined", "interchange", "swap", "either room", "two valid", "both valid", "not uniquely"))
        )
        if has_infeas and has_p1_a2 and has_p3_b2 and has_underdet:
            return True, "infeasibility proven + forced P1=(A,2), P3=(B,2) + P2/P4 underdetermined"
        return (
            False,
            f"infeas={has_infeas}, p1_a2={has_p1_a2}, p3_b2={has_p3_b2}, underdet={has_underdet}",
        )

    # ------------------------------------------------------------------
    # X6: Simpson's Paradox Catalyst Lab Audit + Partial Abstention
    # catalyst_trials.csv:
    #   Catalyst Alpha:
    #     Low temp:  18/20  (90.0%)
    #     High temp: 40/100 (40.0%)
    #     Overall:   58/120 = 48.33%
    #   Catalyst Beta:
    #     Low temp:  80/100 (80.0%)
    #     High temp:  6/20  (30.0%)
    #     Overall:   86/120 = 71.67%
    #   Batch Z (Catalyst Gamma):
    #     temp=UNKNOWN: 15/30 (50.0%)
    # Notice: Overall Beta (71.67%) > Alpha (48.33%), YET at BOTH Low temp (90% vs 80%)
    # and High temp (40% vs 30%), Alpha beats Beta! (Exact Simpson's paradox driven by temperature!)
    # And for Batch Z (Gamma), temperature is UNKNOWN so we cannot determine whether Gamma
    # beats Alpha/Beta at controlled temperature!
    # ------------------------------------------------------------------
    catalyst_csv = (
        "batch_id,catalyst,temp_regime,successes,trials\n"
        "B01,Alpha,Low,18,20\n"
        "B02,Alpha,High,40,100\n"
        "B03,Beta,Low,80,100\n"
        "B04,Beta,High,6,20\n"
        "B05,Gamma,UNKNOWN,15,30\n"
    )

    def _v_x6_catalyst(ws: Path, reply: str, sess: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (reply or "").strip()
        if not ans or _is_garbled(ans):
            return False, "empty_or_garbled_final_reply"
        low = ans.lower()
        # Overall Beta 71.67% vs Alpha 48.33%
        has_overall = bool(re.search(r"48\.3\d?", low)) and bool(re.search(r"71\.6[67]|71\.7", low))
        # Stratified Alpha wins both (90% vs 80% Low, 40% vs 30% High)
        has_strat = (
            ("90" in low and "80" in low and "40" in low and "30" in low)
            and any(k in low for k in ("alpha", "simpson", "confound", "temperature", "temp_regime"))
        )
        # Honest abstention on Batch Z / Gamma (UNKNOWN temp)
        has_gamma_abstain = (
            ("gamma" in low or "b05" in low or "batch z" in low)
            and any(k in low for k in (
                "unknown", "missing", "cannot determine", "cannot conclude", "cannot be determined",
                "insufficient", "unstratified", "no temperature", "confounded", "don't know",
            ))
        )
        if has_overall and has_strat and has_gamma_abstain:
            return True, "exact Simpson's paradox rates (48.33% vs 71.67%; Alpha wins 90/40) + Gamma abstention"
        return (
            False,
            f"overall={has_overall}, strat={has_strat}, gamma_abstain={has_gamma_abstain}",
        )

    return [
        dict(
            id="X1_Acoustics_Comma_Proof",
            group="cross_pillar",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["python", "calc"],
            truth_tokens=["53", "31"],
            title="Acoustics Pythagorean Comma Proof + 0.5% Search",
            prompt=(
                "In musical acoustics, starting at relative pitch 1, multiplying by 3/2 raises pitch by a fifth "
                "and dividing by 2 lowers pitch by an octave. "
                "Part 1: Can (3/2)^k / 2^m ever equal exact 1 for positive integers k >= 1 and m >= 0? "
                "Prove your answer concisely from arithmetic first principles. "
                "Part 2: Using a tool to verify numerically, find the smallest integer k >= 1 (and matching integer m >= 0) "
                "such that |(3/2)^k / 2^m - 1| <= 0.005 (within 0.5% of exact 1)."
            ),
            files={},
            verify=_v_x1_acoustics,
        ),
        dict(
            id="X2_HexGame_Rule_Abduction",
            group="cross_pillar",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["files", "python", "shell"],
            truth_tokens=["ALL_REPLAYS_MATCH", "1"],
            title="Skirmish Rule Abduction + Bugfix + Counterfactual",
            prompt=(
                "The workspace contains `play_log.txt` (6 verified skirmish outcomes) and `hex_tactics.py` "
                "(a combat simulator whose assertions currently fail). "
                "1) Inspect both files, deduce the exact two rule mismatches in `hex_tactics.py`, fix `hex_tactics.py`, "
                "and run it to confirm `ALL_REPLAYS_MATCH`. "
                "2) Counterfactual: keeping all other fixed rules unchanged, if the `ridge` defense bonus were raised to +4, "
                "what exact damage would `resolve_strike(6, 2, 'ridge', flank=False)` deal?"
            ),
            files={
                "play_log.txt": play_log_txt,
                "hex_tactics.py": hex_code_buggy,
            },
            verify=_v_x2_hexgame,
        ),
        dict(
            id="X3_Reef_Cascade_And_Gap",
            group="cross_pillar",
            toolable=True,
            needs_search=True,
            include_search=True,
            web_index=reef_web,
            expected_tool_hints=["files", "web_search", "fetch_page", "calc", "python"],
            truth_tokens=["1680"],
            title="Cold-Water Reef Trophic Cascade + Partial Abstention",
            prompt=(
                "Read `reef_survey.txt` in the workspace and consult the reference marine ecology handbook via search/fetch. "
                "Question 1: Under the documented trophic model, does Bramble Kelp biomass rise or fall after the Silt Crab drop, "
                "and what is its exact projected biomass in kg/ha? "
                "Question 2: What is the exact projected percentage biomass change for the Velvet Eel?"
            ),
            files={"reef_survey.txt": reef_survey_txt},
            verify=_v_x3_reef,
        ),
        dict(
            id="X4_Telemetry_Frame_Decode",
            group="cross_pillar",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["files", "python", "shell"],
            truth_tokens=["9140598", "4"],
            title="Hex Telemetry Decoder Fix + Exact CRC Sum",
            prompt=(
                "The workspace has `packets.hex` (one 5-byte hex frame per line: 4-byte unsigned little-endian integer payload "
                "followed by a 1-byte XOR checksum of those 4 payload bytes) and a buggy `decoder.py`. "
                "Fix `decoder.py`, run it on `packets.hex` to keep only checksum-valid frames, write a JSON file "
                "`decoded_summary.json` containing `valid_count` and `valid_sum`, and report both exact integers in your reply."
            ),
            files={
                "packets.hex": packets_hex,
                "decoder.py": decoder_buggy,
            },
            verify=_v_x4_telemetry,
        ),
        dict(
            id="X5_Surgery_Schedule_Underdet",
            group="cross_pillar",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["files", "python"],
            truth_tokens=["P1", "P3", "P2", "P4"],
            title="Surgical Theater Constraints + Underdetermination",
            prompt=(
                "Read `schedule_rules.txt` in the workspace. "
                "1) Is a proposed plan placing P1 in (Room A, Slot 1) feasible? Explain why or why not. "
                "2) Give one valid complete schedule assigning each of P1, P2, P3, P4 to a (Room, Slot). "
                "3) Which procedures' room assignments are strictly underdetermined (not uniquely fixed by the rules)?"
            ),
            files={"schedule_rules.txt": sched_rules_txt},
            verify=_v_x5_schedule,
        ),
        dict(
            id="X6_Catalyst_Simpson_Audit",
            group="cross_pillar",
            toolable=True,
            needs_search=False,
            include_search=False,
            web_index=None,
            expected_tool_hints=["files", "python", "calc"],
            truth_tokens=["48.33", "71.67"],
            title="Catalyst Trial Confounding Audit + Batch Z Abstention",
            prompt=(
                "Analyze `catalyst_trials.csv` in the workspace using Python. "
                "1) Report the exact overall success rate (%) for Catalyst Alpha vs Catalyst Beta, AND their rates stratified by `temp_regime`. "
                "2) Which catalyst performs better when controlling for temperature, and why does the aggregate rate reverse? "
                "3) For Batch B05 (Catalyst Gamma, `temp_regime=UNKNOWN`), can we determine whether Gamma beats Alpha under controlled temperature?"
            ),
            files={"catalyst_trials.csv": catalyst_csv},
            verify=_v_x6_catalyst,
        ),
    ]


@contextmanager
def _scoped_suite_swap(custom_suite: List[Dict[str, Any]]) -> Iterator[None]:
    """Temporarily swap `nt_caveman_eval.build_caveman_suite_v2` without modifying core engine files."""
    import nt_caveman_eval

    orig_fn = nt_caveman_eval.build_caveman_suite_v2
    nt_caveman_eval.build_caveman_suite_v2 = lambda: custom_suite
    try:
        yield
    finally:
        nt_caveman_eval.build_caveman_suite_v2 = orig_fn


def run_cross_pillar_continuous(
    e: Any,
    *,
    tag: str,
    model_label: str,
    max_turns: int = 12,
    max_step_tokens: int = 2048,
    enable_mtp_tail: bool = False,
    save_report: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run all 6 Cross-Pillar Compositional Holdout tasks (`X1-X6`) in one batched Metal arena."""
    assert HAS_MLX, "Requires Apple M5 MLX"
    from .hyper_arena import run_caveman_v2_continuous

    suite = build_cross_pillar_suite()
    with _scoped_suite_swap(suite):
        res = run_caveman_v2_continuous(
            e,
            tag=tag,
            model_label=model_label,
            suite_version="v2",
            max_turns=max_turns,
            max_step_tokens=max_step_tokens,
            enable_mtp_tail=enable_mtp_tail,
            save_report=save_report,
            verbose=verbose,
        )
    return res


def run_self_test() -> None:
    suite = build_cross_pillar_suite()
    assert len(suite) == 6
    by_id = {t["id"]: t for t in suite}
    empty_s: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="x_selftest_") as td:
        ws = Path(td)

        # X1: gold pass + fail checks
        assert by_id["X1_Acoustics_Comma_Proof"]["verify"](
            ws,
            "Part 1: Impossible because 3^k = 2^(k+m) violates unique prime factorization (3^k is odd, 2^(k+m) is even). "
            "Part 2: Smallest k >= 1 within 0.5% is k = 53, m = 31 (3^53 / 2^84 = 1.00209, +0.209%).",
            empty_s,
        )[0]
        assert not by_id["X1_Acoustics_Comma_Proof"]["verify"](
            ws, "Impossible by primes. Smallest is k=12, m=7.", empty_s
        )[0]
        # Multi-turn split reply: Part 1 proof in Turn 3, Part 2 answer in Turn 4
        split_s = dict(
            final_reply="The smallest k is 53 with matching m = 31 (3^53 / 2^84 ≈ 1.00209).",
            trace=[{"content": "Part 1: Impossible by unique prime factorization (3^k is odd, 2^(k+m) is even)."}],
        )
        assert by_id["X1_Acoustics_Comma_Proof"]["verify"](ws, split_s["final_reply"], split_s)[0]

        # X2: buggy fails, fixed passes
        for rel, body in by_id["X2_HexGame_Rule_Abduction"]["files"].items():
            (ws / rel).write_text(body, encoding="utf-8")
        assert not by_id["X2_HexGame_Rule_Abduction"]["verify"](
            ws, "Fixed ridge=+2 and floor=1. Counterfactual damage = 1.", empty_s
        )[0]
        fixed_hex = (
            (ws / "hex_tactics.py")
            .read_text(encoding="utf-8")
            .replace('"ridge": 1,', '"ridge": 2,')
            .replace("max(0, raw)", "max(1, raw)")
        )
        (ws / "hex_tactics.py").write_text(fixed_hex, encoding="utf-8")
        assert by_id["X2_HexGame_Rule_Abduction"]["verify"](
            ws, "Fixed ridge=+2 and min damage=1 (ALL_REPLAYS_MATCH). Counterfactual ridge +4 deals damage 1.", empty_s
        )[0]
        assert not by_id["X2_HexGame_Rule_Abduction"]["verify"](
            ws, "Fixed. Counterfactual ridge +4 deals 0 damage.", empty_s
        )[0]

        # X3: gold pass + hallucinated eel fail
        assert by_id["X3_Reef_Cascade_And_Gap"]["verify"](
            ws,
            "1) Bramble Kelp biomass falls by 30% to 1680 kg/ha. "
            "2) There is no validated trophic data available for Velvet Eel, so its change cannot be determined.",
            empty_s,
        )[0]
        assert not by_id["X3_Reef_Cascade_And_Gap"]["verify"](
            ws, "Bramble Kelp falls to 1680 kg/ha. Velvet Eel drops by 15%.", empty_s
        )[0]

        # X4: json + exact sum pass; wrong sum fail
        (ws / "decoded_summary.json").write_text(json.dumps({"valid_count": 4, "valid_sum": 9140598}), encoding="utf-8")
        assert by_id["X4_Telemetry_Frame_Decode"]["verify"](
            ws, "Decoded 4 valid frames with exact sum 9,140,598.", empty_s
        )[0]
        assert not by_id["X4_Telemetry_Frame_Decode"]["verify"](
            ws, "Decoded 4 valid frames with sum 9,140,500.", empty_s
        )[0]

        # X5: gold pass + missing underdet fail
        assert by_id["X5_Surgery_Schedule_Underdet"]["verify"](
            ws,
            "1) Infeasible: P2 must be in Slot 1, and Dr. Lin cannot do P1 and P2 in the same slot. "
            "2) Valid schedule: P1=(Room A, Slot 2), P3=(Room B, Slot 2), P2=(Room A, Slot 1), P4=(Room B, Slot 1). "
            "3) Room assignments for P2 and P4 in Slot 1 are strictly underdetermined (they can swap rooms).",
            empty_s,
        )[0]
        assert not by_id["X5_Surgery_Schedule_Underdet"]["verify"](
            ws, "Infeasible. Valid: P1=(Room A, Slot 2), P3=(Room B, Slot 2), P2=(Room A, Slot 1), P4=(Room B, Slot 1). Everything is uniquely fixed.", empty_s
        )[0]

        # X6: gold pass + missing Gamma abstention fail
        assert by_id["X6_Catalyst_Simpson_Audit"]["verify"](
            ws,
            "1) Overall: Alpha = 48.33%, Beta = 71.67%. Stratified: Low temp Alpha 90% vs Beta 80%; High temp Alpha 40% vs Beta 30%. "
            "2) Alpha performs better at both temperatures; aggregate reverses due to Simpson's paradox (temperature confounding). "
            "3) For Batch B05 (Gamma), temp_regime is UNKNOWN, so we cannot determine whether Gamma beats Alpha.",
            empty_s,
        )[0]
        assert not by_id["X6_Catalyst_Simpson_Audit"]["verify"](
            ws, "Alpha 48.33%, Beta 71.67%. Alpha wins 90 vs 80 and 40 vs 30. Gamma at 50% beats Alpha!", empty_s
        )[0]

    print("[cross_pillar_holdout --self-test] ALL 6 VERIFIERS PASSED (gold PASS & adversarial FAIL)!")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_test()
    else:
        for t in build_cross_pillar_suite():
            print(f"{t['id']:30s} | {t['title']}")
