"""Minimal Token-Level `<tool_call>` Grammar FSM Logit Processor (Interface vs. Intelligence).

Enforces ONLY Qwen4's deterministic XML wrapper structure inside `<tool_call>...</tool_call>`:
    <tool_call>
    <function={name}>
    <parameter={key}>
    {unconstrained value}
    </parameter>
    </function>
    </tool_call>

Zero hardcoded tool names, zero hardcoded parameter names, and 100% unconstrained `<think>`,
prose, and parameter values (code, paths, commands, math). Guarantees the RCM never fails a
reasoning task due to a dropped closing `>` delimiter while keeping 100% of decisions native.
"""

import re
import numpy as np

_IDENT_RE = re.compile(r"^[a-zA-Z0-9_.\-]+$")


class ToolCallGrammarMask:
    """Zero-overhead MLX logits_processor enforcing Qwen4 `<tool_call>` wrapper delimiters."""

    def __init__(self, tok):
        self.tok = tok
        self.V = int(tok.vocab_size)
        self.tc_o = int(tok.control_id("<tool_call>"))
        self.tc_c = int(tok.control_id("</tool_call>"))
        self.stop_ids = set(int(x) for x in tok.stop_ids)

        self.id_nl = tok.tokenize_segment("\n")[0]
        self.id_lt = tok.tokenize_segment("<")[0]
        self.id_gt = tok.tokenize_segment(">")[0]
        self.id_eq = tok.tokenize_segment("=")[0]
        self.id_close_lt = tok.tokenize_segment("</")[0]
        self.id_fn = tok.tokenize_segment("function")[0]
        self.id_param = tok.tokenize_segment("parameter")[0]

        # Precompute identifier token IDs once (~0.3s) for O(1) masking in IN_FN_NAME / IN_PARAM_KEY
        ident_ids = []
        for tid in range(self.V):
            if tid in self.stop_ids or tid == self.tc_o or tid == self.tc_c:
                continue
            s = tok.decode([tid], skip_special_tokens=False)
            if s and _IDENT_RE.fullmatch(s):
                ident_ids.append(tid)
        self._ident_np = np.array(ident_ids, dtype=np.int32)
        self._ident_gt_np = np.array(ident_ids + [self.id_gt], dtype=np.int32)
        self._branch_np = np.array([self.id_lt, self.id_close_lt], dtype=np.int32)

        # Lazy MLX mask caches (built on first call inside GPU context)
        self._mx_masks = None
        self.reset()

    def reset(self):
        self.state = "OUTSIDE"
        self.queue = []
        self.next_state = "OUTSIDE"
        self.name_len = 0
        self.last_len = 0
        self.val_tail = []

    def _ensure_mx(self, mx):
        if self._mx_masks is not None:
            return
        neg_inf = -1e9
        m_ident = np.full((self.V,), neg_inf, dtype=np.float32)
        m_ident[self._ident_np] = 0.0
        m_ident_gt = np.full((self.V,), neg_inf, dtype=np.float32)
        m_ident_gt[self._ident_gt_np] = 0.0
        m_branch = np.full((self.V,), neg_inf, dtype=np.float32)
        m_branch[self._branch_np] = 0.0
        m_val_block = np.zeros((self.V,), dtype=np.float32)
        m_val_block[self.tc_o] = neg_inf
        m_val_block[self.tc_c] = neg_inf
        for sid in self.stop_ids:
            if 0 <= sid < self.V:
                m_val_block[sid] = neg_inf
        self._mx_masks = dict(
            ident=mx.array(m_ident),
            ident_gt=mx.array(m_ident_gt),
            branch=mx.array(m_branch),
            val_block=mx.array(m_val_block),
            single={},
        )

    def _single_mask(self, mx, tid):
        cache = self._mx_masks["single"]
        if tid not in cache:
            arr = np.full((self.V,), -1e9, dtype=np.float32)
            arr[tid] = 0.0
            cache[tid] = mx.array(arr)
        return cache[tid]

    def _advance(self, tok_id):
        """Advance FSM state on the last emitted token ID."""
        if self.state == "OUTSIDE":
            if tok_id == self.tc_o:
                self.queue = [self.id_nl, self.id_lt, self.id_fn, self.id_eq]
                self.next_state = "IN_FN_NAME"
                self.state = "FORCED_SEQ"
                self.name_len = 0
            return

        if self.state == "FORCED_SEQ":
            if self.queue and tok_id == self.queue[0]:
                self.queue.pop(0)
            if not self.queue:
                self.state = self.next_state
                if self.state in ("IN_FN_NAME", "IN_PARAM_KEY"):
                    self.name_len = 0
                elif self.state == "IN_PARAM_VAL":
                    self.val_tail = []
            return

        if self.state == "IN_FN_NAME":
            if tok_id == self.id_gt:
                self.queue = [self.id_nl]
                self.next_state = "AFTER_TAG_NL"
                self.state = "FORCED_SEQ"
            else:
                self.name_len += 1
            return

        if self.state == "AFTER_TAG_NL":
            if tok_id == self.id_lt:
                self.queue = [self.id_param, self.id_eq]
                self.next_state = "IN_PARAM_KEY"
                self.state = "FORCED_SEQ"
            elif tok_id == self.id_close_lt:
                self.queue = [self.id_fn, self.id_gt, self.id_nl, self.tc_c]
                self.next_state = "OUTSIDE"
                self.state = "FORCED_SEQ"
            return

        if self.state == "IN_PARAM_KEY":
            if tok_id == self.id_gt:
                self.queue = [self.id_nl]
                self.next_state = "IN_PARAM_VAL"
                self.state = "FORCED_SEQ"
            else:
                self.name_len += 1
            return

        if self.state == "IN_PARAM_VAL":
            self.val_tail.append(tok_id)
            if len(self.val_tail) > 4:
                self.val_tail.pop(0)
            # Detect `</parameter>` completion (or `</` followed by `parameter` -> force `>\n`)
            if len(self.val_tail) >= 2 and self.val_tail[-2] == self.id_close_lt and self.val_tail[-1] == self.id_param:
                self.queue = [self.id_gt, self.id_nl]
                self.next_state = "AFTER_TAG_NL"
                self.state = "FORCED_SEQ"
            elif len(self.val_tail) >= 3 and self.val_tail[-3:] == [self.id_close_lt, self.id_param, self.id_gt]:
                self.queue = [self.id_nl]
                self.next_state = "AFTER_TAG_NL"
                self.state = "FORCED_SEQ"
            return

    def __call__(self, tokens, logits):
        """mlx_lm logits_processor signature: (tokens_1d, logits_2d) -> logits_2d."""
        import mlx.core as mx

        cur_len = int(tokens.shape[0])
        if self.last_len == 0:
            # First step (prefill end): initialize tracking without consuming prompt tokens
            self.last_len = cur_len
        elif cur_len > self.last_len:
            # Advance on newly generated token(s)
            new_toks = tokens[self.last_len : cur_len].tolist()
            for t in new_toks:
                self._advance(int(t))
            self.last_len = cur_len

        if self.state == "OUTSIDE":
            return logits

        self._ensure_mx(mx)
        if self.state == "FORCED_SEQ":
            mask = self._single_mask(mx, self.queue[0])
        elif self.state in ("IN_FN_NAME", "IN_PARAM_KEY"):
            mask = self._mx_masks["ident"] if self.name_len == 0 else self._mx_masks["ident_gt"]
        elif self.state == "AFTER_TAG_NL":
            mask = self._mx_masks["branch"]
        elif self.state == "IN_PARAM_VAL":
            mask = self._mx_masks["val_block"]
        else:
            return logits

        return logits + mask.astype(logits.dtype)
