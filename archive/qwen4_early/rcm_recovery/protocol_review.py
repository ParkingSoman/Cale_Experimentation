"""Post-parse diagnostics. No parsing repairs and no changes to tool execution."""

import re


def tool_status(valid, calls, content, required=False, correct=None):
    if not valid:
        return "malformed_call_or_protocol"
    if calls:
        return "wrong_call" if correct is False else "valid_call"
    if re.search(
        r"</?(?:tool_call|function(?:-name)?|parameters?(?:-value)?)(?:[=\s>]|$)",
        content,
        re.I,
    ):
        return "tool_like_text"
    return "no_call" if required else "direct_answer"
