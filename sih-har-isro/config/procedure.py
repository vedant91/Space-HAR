"""Offline mapping of controlled instructions to the bundled BAS action vocabulary."""
import re
from pathlib import Path

from config.experiment_config import EXPERIMENT_STEPS

BAS_CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "lstm_blender_core.pt"
ACTIONS = {step["id"]: step for step in EXPERIMENT_STEPS}


def action_for(instruction):
    """Only map complete instructions. Extra conditions need operator review."""
    text = " ".join(instruction.casefold().strip(" .!").split())
    text = re.sub(r"\bthe ", "", text)
    text = re.sub(r"^pick up ", "pick ", text)
    text = re.sub(r"^(inspect|check) ", "examine ", text)
    return next((label for label, action in ACTIONS.items() if text == action["name"].casefold()), None)


TRANSFER_CHECKPOINT = BAS_CHECKPOINT.with_name("transfer.pt")
TRANSFER_LINES = "\n".join(f"{verb} the {color} box" for color in ("red", "white")
                           for verb in ("Pick up", "Check", "Throw"))


def transfer_action(line):
    match = re.fullmatch(r"(pick(?: up)?|check|inspect|examine|throw) (?:the )?(red|white) box",
                         " ".join(line.lower().strip(" .!").split()))
    if not match:
        raise ValueError(f"Unsupported transfer instruction: {line}. Use pick, check or throw and a red or white box.")
    verb, color = match.groups()
    return {"pick up":"pick", "inspect":"check", "examine":"check"}.get(verb,verb)+"_"+color


CARRY_PHASES = ("pick", "move", "place")
# "a" and "an" only before another word: "rack a" is a name, "pick up a laptop" is a sentence.
_ARTICLES = re.compile(r"\b(?:the|my|our)\b|\b(?:a|an)\b(?= \w)")
_PICK = re.compile(r"(?:pick up|pick|grab|take|lift) (?P<obj>.+?)(?: from (?P<src>.+))?")
_MOVE = re.compile(r"(?:move|carry|bring|transport|float) (?P<obj>.+?)(?: (?:to|toward|towards|into|onto|in) (?P<dst>.+))?")
_PLACE = re.compile(r"(?:place|put|set|store|stow|leave|deposit|secure) (?P<obj>.+?) (?:in|on|at|into|onto|to|inside) (?P<dst>.+)")


def _name(text):
    return " ".join(_ARTICLES.sub(" ", re.sub(r"[^a-z0-9]+", " ", text.casefold())).split())


def check_unique_names(names, what):
    """Names must stay distinct, and nonempty, after the normalisation sentences are matched with."""
    seen = {}
    for name in names:
        key = _name(name)
        if not key:
            raise ValueError(f"A {what} name needs letters or digits: {name!r}.")
        if key in seen:
            raise ValueError(f"{what.capitalize()}s {seen[key]!r} and {name!r} cannot be told apart in a sentence.")
        seen[key] = name


def carry_step(line, objects, regions):
    """One plain-English line -> what the camera must show, or manual review.

    Recognised: "Pick up the laptop [from rack a]", "Move the laptop",
    "Place the laptop in rack b" (also put / set / store / stow ...). Names
    must be the project's objects and regions; a recognised sentence naming
    anything else is an error, never silently manual. A sentence that matches
    no pattern stays a crew-confirmed step: the camera cannot see "check the
    seal" or "read the gauge". A line starting "Crew:" is always crew-confirmed,
    for a sentence that starts like an action but is not one ("Crew: take a
    photo of the laptop"). A destination on "move" is refused, because arrival
    is only verified by a place step.
    """
    if re.match(r"\s*crew\s*:", line, re.I):
        return {"action": "manual"}
    text = _name(line)
    known_objects = {_name(o): o for o in objects}
    known_regions = {_name(r): r for r in regions}

    def pick_of(group, table, what):
        key = _name(group)
        if key not in table:
            raise ValueError(f"Unknown {what} {group.strip()!r} in {line!r}. Known: {', '.join(sorted(table.values())) or 'none'}. "
                             f"For a crew-confirmed step that only sounds like an action, start the line with 'Crew:'.")
        return table[key]

    for phase, pattern in (("pick", _PICK), ("move", _MOVE), ("place", _PLACE)):
        match = pattern.fullmatch(text)
        if not match:
            continue
        found = match.groupdict()
        step = {"phase": phase, "object": pick_of(found["obj"], known_objects, "object")}
        step["action"] = f"{phase}:{step['object']}"
        if found.get("src"):
            step["from"] = pick_of(found["src"], known_regions, "region")
        if found.get("dst"):
            if phase == "move":
                raise ValueError(f"{line!r}: a move is verified by travel only. Verify arrival with a 'Place {step['object']} in {found['dst']}' step.")
            step["to"] = pick_of(found["dst"], known_regions, "region")
        return step
    return {"action": "manual"}


def check_carry_order(steps):
    """Per object: pick, move, place in that order, each at most once."""
    last = {}
    for step in steps:
        if step.get("action") == "manual":
            continue
        rank = CARRY_PHASES.index(step["phase"])
        if rank <= last.get(step["object"], -1):
            raise ValueError(f"{step['name']!r}: {step['object']} must go pick, move, place, each once. Use crew confirmation for repeats.")
        last[step["object"]] = rank


def parse_region_lines(text):
    """'rack a: 0.1 0.4 0.4 0.7' per line (spaces or commas) -> {name: [x0, y0, x1, y1]}."""
    regions = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, sep, numbers = line.partition(":")
        try:
            box = [float(v) for v in numbers.replace(",", " ").split()]
        except ValueError:
            box = []
        if not sep or not name.strip() or len(box) != 4:
            raise ValueError(f"Region line {line.strip()!r}: write 'name: x0 y0 x1 y1' with fractions of the image.")
        if name.strip() in regions:
            raise ValueError(f"Region {name.strip()!r} is listed twice.")
        regions[name.strip()] = box
    return regions


def make_carry_procedure(name, instructions, objects, regions, voice=True):
    """Project JSON for the named-object library. `objects` are names,
    `regions` maps names to normalised (x0, y0, x1, y1)."""
    from config.project import check_regions  # one validator for the file and the editor
    name = name.strip()
    project_id = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    lines = [line.strip() for line in instructions.splitlines() if line.strip()]
    if not project_id or not lines:
        raise ValueError("Enter a project name with letters or digits and at least one instruction.")
    objects = [o.strip() for o in objects if o.strip()]
    if not objects:
        raise ValueError("List at least one object, one name per line.")
    check_unique_names(objects, "object")
    regions = check_regions(regions)
    steps = []
    for number, line in enumerate(lines, 1):
        found = carry_step(line, objects, regions)
        steps.append({"id": number, "name": line, **{k: v for k, v in found.items() if k in ("action", "from", "to")}})
    check_carry_order([{**s, **carry_step(s["name"], objects, regions)} for s in steps])
    return dict(id=project_id, name=name, library="carry", detector=f"{project_id}.detector.pt",
                objects=objects, regions={k: list(v) for k, v in regions.items()}, steps=steps,
                voice={"enabled": voice})


def make_procedure(name, instructions, voice=True, custom=False, transfer=False):
    name = name.strip()
    project_id = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    lines = [line.strip() for line in instructions.splitlines() if line.strip()]
    if not project_id or not lines:
        raise ValueError("Enter a project name with letters or digits and at least one instruction.")
    steps = []
    for number, line in enumerate(lines, 1):
        entry = {"id": number, "name": line}
        if transfer:
            if custom:
                raise ValueError("Select only one model.")
            entry["action"] = transfer_action(line)
            if steps and entry["action"] == steps[-1]["action"]:
                raise ValueError("Consecutive identical transfers are unsupported.")
        elif not custom:
            action = action_for(line)
            # A sustained gesture cannot establish that a second repetition occurred.
            if steps and action == steps[-1].get("action"):
                action = None
            entry["action"] = action or "manual"
        steps.append(entry)
    project = dict(id=project_id, name=name, steps=steps, voice={"enabled": voice})
    if custom:
        project["checkpoint"] = f"{project_id}.pt"
    else:
        project["library"] = "transfer" if transfer else "bas"
    return project


def bind_action(entry, action):
    """Check what a BAS action can establish before attaching automatic confirmation."""
    if action == "manual":
        entry["manual"] = True
        entry["voice_cue"] = f"Step {entry['number']}. {entry['name']}. Confirm manually when done."
        return
    if type(action) is not int or action not in ACTIONS or action_for(entry["name"]) != action:
        raise ValueError(f"Unsupported BAS action for {entry['name']!r}. Use manual review or train a project.")
    entry["action"] = action
    entry["required_objects"] = ACTIONS[action]["required_objects"]
