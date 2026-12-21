"""Structural dictation commands for the general dictate path.

Spoken phrases become document structure the cleanup LLM can't infer from
audio: line breaks, paragraph breaks, an undo, and fenced code blocks.
Deliberately structural-only — no "period"/"comma" word commands, which
collide constantly with ordinary speech.

Applied AFTER sanitize_for_injection and only on the dictate target, so the
only newlines that can reach the clipboard come from recognized command
phrases — never from raw transcript bytes. The Claude Code send path never
runs this (it stays raw and single-line).
"""

# Longest phrases first so "end code block" wins over "code block".
_COMMANDS: list[tuple[tuple[str, ...], str]] = [
    (("end", "code", "block"), "END_CODE"),
    (("new", "paragraph"), "PARAGRAPH"),
    (("new", "line"), "NEWLINE"),
    (("scratch", "that"), "SCRATCH"),
    (("code", "block"), "CODE"),
]
FENCE = "```"
# Whisper punctuates commands like any phrase: "First, new line, second."
_PUNCT = ".,!?;:"
# "a new line of holsters", "the code block below": talking about it, not to us
_DETERMINERS = frozenset(
    "a an the this that these those some our my your their his her its each every "
    "another brand whole entire".split()
)


def _is_prose(name: str, before: str, last: str, after: str) -> bool:
    """Is a matched phrase ordinary speech rather than a command?"""
    if name in ("NEWLINE", "PARAGRAPH", "CODE"):
        bare_ending = last[-1] not in _PUNCT
        return before in _DETERMINERS or (bare_ending and after == "of")
    return False


def _tokenize(text: str) -> list[tuple[str, str]]:
    """(name, literal) events; commands greedily longest-matched. `literal`
    keeps the original words so an out-of-context command can render verbatim."""
    words = text.split()
    lower = [w.lower() for w in words]
    events: list[tuple[str, str]] = []
    i, n = 0, len(words)
    while i < n:
        for phrase, name in _COMMANDS:
            end = i + len(phrase)
            # punctuation is only allowed after the phrase's last word
            heard = (*lower[i : end - 1], *(w.rstrip(_PUNCT) for w in lower[end - 1 : end]))
            if heard == phrase and not _is_prose(
                name,
                # words of a previous command ("scratch that, new line") don't count
                lower[i - 1] if events and events[-1][0] == "WORD" else "",
                lower[end - 1],
                lower[end] if end < n else "",
            ):
                events.append((name, " ".join(words[i:end])))
                i = end
                break
        else:
            events.append(("WORD", words[i]))
            i += 1
    return events


def apply_commands(text: str, enabled: bool = True) -> str:
    if not enabled:
        return text

    out: list[str] = []
    current: list[str] = []
    pending = ""  # separator carried to the next normal line ("nl" | "para")
    in_code = False
    code_lines: list[str] = []
    code_current: list[str] = []

    def append_line(line: str) -> None:
        nonlocal pending
        if out and pending == "para":
            out.append("")  # blank line -> paragraph gap
        out.append(line)
        pending = ""

    def flush() -> None:
        if current:
            # "First line, new line" leaves a dangling comma at the break
            append_line(" ".join(current).rstrip(",;"))
            current.clear()

    def flush_code_line() -> None:
        code_lines.append(" ".join(code_current))
        code_current.clear()

    def close_code() -> None:
        nonlocal in_code
        if code_current:
            flush_code_line()
        out.extend(code_lines)  # verbatim; no paragraph logic inside a block
        out.append(FENCE)
        code_lines.clear()
        in_code = False

    for name, literal in _tokenize(text):
        if in_code:
            if name == "END_CODE":
                close_code()
            elif name == "NEWLINE":
                flush_code_line()
            elif name == "PARAGRAPH":
                flush_code_line()
                code_lines.append("")
            elif name == "SCRATCH":
                code_current.clear()
            else:  # WORD or a nested CODE — keep the words as literal code
                code_current.extend(literal.split())
            continue
        if name == "WORD":
            current.append(literal)
        elif name == "NEWLINE":
            flush()
            pending = "nl"
        elif name == "PARAGRAPH":
            flush()
            pending = "para"
        elif name == "SCRATCH":
            current.clear()  # drop the current line back to its last break
        elif name == "CODE":
            flush()
            append_line(FENCE)
            in_code = True
        elif name == "END_CODE":
            current.extend(literal.split())  # no open block -> literal words

    if in_code:
        close_code()
    else:
        flush()
    return "\n".join(out)
