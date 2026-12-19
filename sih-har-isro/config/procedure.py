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
