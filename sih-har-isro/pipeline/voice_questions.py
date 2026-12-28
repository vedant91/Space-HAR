"""What the crew says to the program during a run: which sentences are for it, what they mean, and what it answers.

A sentence for the program begins with "Monitor". The answers come from the procedure and from its state, never from
anywhere else: a made-up instruction would be worse than none. pipeline/voice_input.py turns the sound into sentences.
"""
from __future__ import annotations

import math
import re
import time

from config.procedure import ACTIONS
from pipeline.voice_alert import VoiceAlertSystem

# "Mother" is how the recogniser writes "Monitor" when the t is spoken softly, as many Americans do.
CALLED = re.compile(r"(?:(?:hey|ok|okay)\W+)?(?:monitor(?:s|ed)?|mother)\b\W*", re.IGNORECASE)
WAIT_S = 8                                    # for the question, after "Monitor" alone

_ONES = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
NUMBERS = {word: n for n, word in enumerate(_ONES, 1)}
for _n, _ten in enumerate("twenty thirty forty fifty sixty".split(), 2):
    NUMBERS |= {_ten: 10 * _n, **{f"{_ten} {one}": 10 * _n + k for k, one in enumerate(_ONES[:9], 1)}}
NUMBERS |= {"to": 2, "too": 2, "for": 4}      # after "step" these are numbers, whatever the recogniser writes
STEP = r"step (?:number )?(?P<step>\d+|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")\b"

# Only a plain statement confirms a step. "Is step 5 done?", "step 5 is done?" and "step 5 is not done" must not.
_FINISHED = "(?:done|finished|complete|completed|confirmed)"
CONFIRMS = [re.compile(p) for p in (
    rf"(?:(?:i|we)(?: have|'ve| did)? |(?:i'm|we're|i am|we are) )?(?:finished|completed|done|did)(?: with)? {STEP}",
    rf"(?:i|we) ?finish(?:ed)? {STEP}",        # "finished" is often heard without its end
    rf"(?:please )?confirm(?:s|ed)? {STEP}",
    rf"{STEP} (?:is |was |sees |has been )?{_FINISHED}(?: now)?")]                      # "sees" is a misheard "is"

# The first pattern found says what a sentence is about. It need not be heard word for word: an answer does no harm.
TOPICS = [(topic, re.compile(pattern)) for topic, pattern in (
    ("refused", r"^(?:please )?(?:stop|start|restart|quit|end|cancel|pause)\b|(?<!did i )(?<!did we )\bskip\b"),
    ("finished", rf"\b(?:{_FINISHED}|finish)\b"),
    ("hearing", r"\b(?:hear me|are you there|hello)\b"),
    ("wrong", r"\b(?:wrong|right|okay|ok|problem|why|mis\w*|skip\w*|left out|forgot|hold|error)\b"),
    ("next", r"\b(?:next|after|then)\b"),
    ("progress", r"\b(?:far|left|many|long|time|status|progress|(?:which|what) step|where are we|where am i)\b"),
    ("help", r"\b(?:help\w*|do|how|repeat|again|say|what|where|explain)\b"))]
UNCHECKED = "Steps are not being checked. Too few pictures arrive."
HINT = "You can ask: help, what is next, what is wrong, or how far are we."


class Questions:
    """Picks out what is said to the program. Everything else the crew says is none of its business."""

    def __init__(self):
        self._called = -math.inf

    def addressed(self, sentence: str, now: float | None = None) -> str | None:
        """The words after "Monitor", or None. After "Monitor" alone the next sentence counts."""
        now = time.monotonic() if now is None else now
        waiting, self._called = now - self._called < WAIT_S, -math.inf
        parts = re.split(r"(?<=[.!?])\s+", sentence)           # what was said to somebody else may come before it
        call = next((i for i in reversed(range(len(parts))) if CALLED.match(parts[i])), None)
        words = sentence if waiting else ""
        if call is not None:
            words = CALLED.sub("", parts[call], count=1) or " ".join(parts[call + 1:])
        words = words.strip(" .,:;!")
        if call is not None and not words:
            self._called = now
        return re.sub(r"\bhell\b", "help", words, flags=re.IGNORECASE) or None      # a common mishearing, which would be in the log


def number(text: str) -> int:
    """What STEP has found, as a number."""
    text = text.lower()
    return int(text) if text.isdecimal() else NUMBERS[text]


def understood(words: str) -> tuple[str, int | None]:
    """The topic of a sentence and the step it names. Topic "confirm" is the plain statement that a step is done."""
    text = " ".join(re.sub(r"[^a-z0-9' ]+", " ", words.casefold().replace("’", "'")).split())
    if not words.endswith("?") and (claim := next((match for pattern in CONFIRMS if (match := pattern.fullmatch(text))), None)):
        return "confirm", number(claim["step"])
    named = re.search(STEP, text)
    return next((topic for topic, pattern in TOPICS if pattern.search(text)), ""), number(named["step"]) if named else None


# ── answers ──────────────────────────────────────────────────────────────

_number = VoiceAlertSystem._number            # as it is shown and spoken, not the label of the model


def _do(step: dict) -> str:
    """The instruction. For a step of the crew without "Confirm manually when done", which is meant for the page."""
    return f"{step['name'].rstrip(' .!')}." if step.get("manual") else VoiceAlertSystem._cue(step)


def _due(step: dict) -> str:
    return f"Step {_number(step)} is due. {_do(step)}"


def _how(step: dict) -> str:
    """What confirms it."""
    return f"When it is done, say: Monitor, step {_number(step)} is done." if step.get("manual") else f"The camera has to see it. {_do(step)}"


def _duration(seconds: float) -> str:
    parts = [(int(seconds) // 60, "minute"), (int(seconds) % 60, "second")]
    return " and ".join(f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in parts if n) or "0 seconds"


def _about(asked: int, step: dict, confirmed: dict[int, bool]) -> str:
    """Whether step `asked` is `confirmed`. `step` is the one that is due."""
    if asked not in confirmed:
        return f"There is no step {asked}. {_due(step)}"
    if asked < _number(step):                 # not checked: before the part of a recording that is watched
        return f"Step {asked} {'is confirmed' if confirmed[asked] else 'was not checked'}. {_due(step)}"
    if asked > _number(step):
        return f"Step {asked} is not confirmed. Step {_number(step)} comes first. {_do(step)}"
    return f"Step {asked} is not confirmed. {_how(step)}"


def _help(step: dict, plan: list[dict]) -> str:
    text = step.get("help") or ACTIONS.get(step.get("action"), {}).get("help")
    more = [part for part in (text, _how(step) if step.get("manual") else None) if part]
    return " ".join([f"Step {_number(step)} of {len(plan)}.", _do(step), *(more or ["There is no help text for this step."])])


def _wrong(step: dict, held: bool, checking: bool) -> str:
    if not checking:
        return UNCHECKED
    return f"Step {_number(step)} was left out. {_do(step)}" if held else f"No step was left out. {_due(step)}"      # more is not known


def _next(step: dict, after: dict | None) -> str:
    return f"Now step {_number(step)}. {_do(step)} " + (f"Then step {_number(after)}. {_do(after)}" if after else "That is the last step.")


def answer(words: str, machine, checking: bool = True, seconds: float = 0) -> tuple[str, int | None]:
    """What to say, and the id of a step that the crew has just confirmed: the voice will tell that by itself.
    machine: the ExperimentStateMachine. checking: False while too few pictures arrive. seconds: since the run began."""
    step, plan = machine.current_step, machine.protocol_steps
    if step is None:
        return "All steps are confirmed. The experiment is complete.", None
    topic, asked = understood(words)
    if topic == "confirm" and asked == _number(step) and step.get("manual"):
        return "" if checking else UNCHECKED, step["id"]
    done = {record.step_id for record in machine.step_records if record.status.name == "COMPLETED"}
    if topic in ("confirm", "finished"):
        return _about(asked or _number(step), step, {_number(s): s["id"] in done for s in plan}), None
    return {
        "refused": f"That is not possible by voice. {_due(step)}",
        "hearing": f"I can hear you. {HINT}",
        "wrong": _wrong(step, machine.recovery_required, checking),
        "next": _next(step, machine.next_step),
        "progress": f"{len(done)} of {len(plan)} steps are confirmed after {_duration(seconds)}. {_due(step)}",
        "help": _help(step, plan),
    }.get(topic, f"I did not understand. {HINT}"), None
