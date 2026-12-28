"""
An experiment that somebody speaks instead of typing it. Each sentence is a step, unless it is one of the COMMANDS below,
which take the ways in which the recogniser hears them, too. The page shows the draft, and hear() returns what the
program says to a sentence, so that a mishearing is noticed at once.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from functools import partial
import re

from config.experiment_config import EXPERIMENT_STEPS
from gui.console import Console
from pipeline.voice_questions import STEP, number

# The instructions the camera can check, as people say them: "Pick up the red box".
_split = [step["name"].split(" ", 1) for step in EXPERIMENT_STEPS]
KNOWN = [(verb.lower(), thing.lower(), f"{verb}{' up' if verb == 'Pick' else ''} the {thing.lower()}") for verb, thing in _split]
SAME = {"inspect": "examine", "check": "examine", "fake": "pick", "flees": "place"}       # the last two are how they are heard
OTHER = re.compile(r"(?:re|dis|un)\w+|pack|kick|tick")               # "Replace" looks like "place" and is something else
ASK_NAME, ASK_NUMBER = "What is the name of the experiment?", "Say the number of the step."
SPEAK = "Say one step after the other."
PART = re.compile(r"(?:(?:and|then|he|she|we|i|please(?! the)) )*(\w+)(?: up)?(?: (?:the|a))? (" + "|".join(sorted({k[1] for k in KNOWN})) + r")(?: |$)")


def known(sentence: str) -> list[str]:
    """The instructions in it when it holds nothing but some that the camera can check, else nothing.
    Verbs that were heard a little wrong are put right, such as "He examined the red box"."""
    text, at, found = " ".join(re.sub(r"\W+", " ", sentence.lower()).split()), 0, []
    while part := PART.match(text, at):
        verb = SAME.get(part[1], part[1])               # ponytail: a list of what was met, words that sound alike need a dictionary
        alike, phrase = max((SequenceMatcher(None, v, verb).ratio(), phrase) for v, thing, phrase in KNOWN if thing == part[2])
        if alike < .7 or OTHER.fullmatch(verb):         # "close" and "open" are .44
            return []
        found.append(phrase)
        at = part.end()
    return found if at == len(text) else []


def _capital(text: str) -> str:
    text = text.strip(" .,:;!?")
    return text[:1].upper() + text[1:]


def _step(text: str) -> str:
    """ "Right down the temperature" sounds the same, so nobody would hear the mistake."""
    return re.sub(r"^Right\b", "Write", _capital(text))


class Dictation:
    def __init__(self, form: dict, save):
        """form: what the page's form holds already, as for `save`, which is Console.save(). ValueError says what is wrong."""
        if not isinstance(form, dict):
            raise ValueError("Unknown request.")
        self.name, self.file, self._save = form.get("name") or "", form.get("file"), save
        lines = form.get("steps") or []
        checked = Console.draft(self.name or "draft", lines or ["no step yet"], form.get("help") if lines else None)["steps"]
        self.steps = [(step["name"], step.get("help", "")) for step in checked] if lines else []
        self.over, self.saved = False, None             # after "save" and "stop"; the name it was saved under
        self._before, self._asked = [], None            # for "undo", and what the next sentence is about
        self._rest, self._alone = [], True              # sentences of the same line still to be done, and whether it had only one
        self._show("", "")

    def begin(self) -> str:
        """What the program says first."""
        self._asked, answer = (None, SPEAK) if self.name else (self._name, ASK_NAME)
        self._show("", answer)
        return answer

    def _show(self, heard, answer):
        """`draft` is for the page, whose thread must never meet a half-changed one."""
        self.draft = {"name": self.name, "file": self.file, "steps": [{"name": text, "help": help_, "crew": crew} for (text, help_), crew in zip(self.steps, self._crew())],
                      "heard": heard, "answer": answer}

    def _crew(self) -> list[bool]:
        """Which steps the crew confirms. ValueError says what is too long."""
        if not self.steps:
            return []
        checked = Console.draft(self.name or "draft", *map(list, zip(*self.steps)))
        return [step["action"] == "manual" for step in checked["steps"]]

    def hear(self, line: str) -> str:
        """The answer, "" for none. A line holds several sentences when the pauses between them were short."""
        self._rest, answers = re.split(r"(?<=[.!?])\s+", line.strip()), []
        self._alone = len(self._rest) == 1
        while self._rest and not self.over:
            answer = self._hear(self._rest.pop(0))
            if not (self._rest and self._asked):         # else the next sentence answers this question
                answers.append(answer)
        answer = " ".join(answers)
        self._show(line, answer)
        return answer

    def _hear(self, sentence):
        before, changes = (self.name, self.steps), len(self._before)
        try:
            answer = self._do(sentence)
            self._crew()
        except ValueError as exc:
            (self.name, self.steps), answer = before, str(exc)
        except OSError as exc:
            answer = f"This could not be saved: {exc.strerror or exc}."          # as the page says it
        if (self.name, self.steps) != before and len(self._before) == changes:       # else it was "undo"
            self._before.append(before)
        return answer

    def _do(self, sentence):
        said, asked, self._asked = sentence.strip(" .,:;!?"), self._asked, None
        order = re.sub(r"^(monitor\W+)?(please\W+)?", "", said, flags=re.IGNORECASE)           # "Monitor" as during a run
        head = order[:-len("please")]
        if order.lower().endswith("please") and head[-1:] in {" ", ",", ";", ":", "-"}:
            order = head.rstrip(" ,;:-")
        for pattern, do in COMMANDS:
            if (match := pattern.fullmatch(order)) and (self._alone or not LETTERS.fullmatch(order)):
                return do(self, **{key: number(value) if key == "step" and value else value for key, value in match.groupdict().items()})
        if asked != self._remove_which and (only := re.fullmatch(STEP, order, re.IGNORECASE)):
            self._asked = partial(self._set, number(only["step"]))
            return ""                                   # or the program would talk over the rest, which comes after a pause
        if asked:
            return asked(said)
        return self._add(known(sentence) or [_step(sentence)])

    def _count(self):
        return f"There {'is 1 step' if len(self.steps) == 1 else f'are {len(self.steps)} steps'}."

    def _add(self, texts):
        self.steps = self.steps + [(text, "") for text in texts]
        return " ".join(f"Step {n}. {self._told(n)}" for n in range(len(self.steps) - len(texts) + 1, len(self.steps) + 1))

    def _told(self, step):
        return f"{self.steps[step - 1][0]}.{' The crew confirms it.' if self._crew()[step - 1] else ''}"

    def _put(self, step, new):
        """Replace a step, or remove it with None. A list of its own, because "undo" keeps the old one."""
        self.steps = [*self.steps[:step - 1], *([new] if new else []), *self.steps[step:]]

    def _set(self, step, text):
        """ "Step 4, close the lid": the next one, or in place of the one with this number."""
        return self._change(step, text) if step <= len(self.steps) else self._add(known(text) or [_step(text)])

    def _change(self, step, text):
        if not 0 < step <= len(self.steps):
            return f"There is no step {step}. {self._count()}"
        if not text:
            self._asked = partial(self._change, step)
            return f"Say the new step {step}."
        found = known(text)
        self._put(step, (found[0] if len(found) == 1 else _step(text), ""))
        return f"Step {step} is now: {self._told(step)}"

    def _remove(self, step, last=None):
        step = len(self.steps) if last else step
        if step is None:
            self._asked = self._remove_which
            return ASK_NUMBER
        if not 0 < step <= len(self.steps):
            return f"There is no step {step}. {self._count()}"
        self._put(step, None)
        return f"Step {step} is removed. {self._count()}"

    def _remove_which(self, said):
        found = re.fullmatch(STEP, "step " + re.sub("^step ", "", said.lower()))
        return self._remove(number(found["step"]) if found else None)

    def _help(self, step, text):
        if not 0 < step <= len(self.steps):
            return f"There is no step {step}. {self._count()}"
        if not text:
            self._asked = partial(self._help, step)
            return f"Say the help for step {step}."
        text, self._rest = " ".join([f"{_capital(text)}.", *self._rest]), []             # it may be longer than a sentence
        self._put(step, (self.steps[step - 1][0], text))
        return f"Help for step {step}: {self.steps[step - 1][1]}"

    def _name(self, text):
        self._asked = self._name                            # until there is one that can be kept
        if not text:
            return ASK_NAME
        Console.draft(text, ["no step yet"])                # ValueError: too long
        self.name, self._asked = _capital(text), None
        return f"The name is {self.name}." + (f" {SPEAK}" if not self.steps else "")

    def _undo(self):
        if not self._before:
            return "There is nothing to undo."
        named = self.name
        self.name, self.steps = self._before.pop()
        return f"Undone. {self.begin()}" if named and not self.name else "Undone."

    def _explain(self):
        return f"{SPEAK} You can also say: Remove step 2. Change step 2 to, and the new text. Help for step 2, and the text. That was wrong. Save."

    def _stop(self):
        self.over = True
        return "Check the steps on the page and save them."

    def _keep(self):
        if not self.steps:
            return "There are no steps yet."
        if not self.name:
            return self.begin()
        try:
            self._save({"name": self.name, "file": self.file, "steps": [s[0] for s in self.steps], "help": [s[1] for s in self.steps]})
        except ValueError:                                  # another experiment has this name
            self._asked = self._name
            raise
        self.over, self.saved = True, self.name
        return f"{self.name} is saved. It has {len(self.steps)} step{'' if len(self.steps) == 1 else 's'}."


LETTERS = re.compile(r"c|see|say", re.IGNORECASE)       # how "Save" is heard now and then, and "Seal check" as "C. J.": they save only as a line of their own

COMMANDS = [(re.compile(pattern, re.IGNORECASE), do) for pattern, do in (
    (r"(?:(?:the )?name(?: of the experiment)?(?: is)?|call it)\b\W*(?P<text>.*)", Dictation._name),
    (rf"(?:remove|delete) (?:the )?(?:(?P<last>last)(?: step| one)?|{STEP}|step)", Dictation._remove),
    (rf"(?:change|chain|replace) {STEP}\W*(?:(?:to|into|with|by)\b\W*)?(?P<text>.*)", Dictation._change),
    (rf"(?:help|health|held) (?:text )?(?:for|to|with|on) {STEP}\W*(?P<text>.*)", Dictation._help),
    (r"help(?: me)?", Dictation._explain),
    (rf"(?!step (?:to|too|for)\b){STEP}\W+(?P<text>.+)", Dictation._set),                 # "Step to the left" is not about step 2
    (r"(?:undo|andu|under|cancel|delete)(?: that| it)?|take (?:that|it) back|that(?:'s| is| was) wrong", Dictation._undo),
    (r"save(?: it| that| this)?|say|see|c|(?:save|savvy|say|see)\W*(?:the |this |we )?experiment", Dictation._keep),
    (r"that(?:'s| is) (?:all|it)|(?:(?:i am|i'm|we are|we're) )?finish(?:ed)?", Dictation._keep),
    (r"stop(?: listening)?", Dictation._stop))]
