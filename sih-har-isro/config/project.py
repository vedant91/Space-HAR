"""Load a procedure and its activity checkpoint from a project JSON file."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from config.procedure import (BAS_CHECKPOINT, TRANSFER_CHECKPOINT, bind_action, carry_step, check_carry_order,
                              check_unique_names, transfer_action)
from config.experiment_config import VOICE_ENABLED, VOICE_REMINDER_INTERVAL_SEC


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    steps: tuple[dict, ...]
    checkpoint: Path
    voice_enabled: bool
    reminder_seconds: float
    system_voice: str | None
    library: str | None = None
    carry: dict | None = None     # named-object library: detector, objects, regions

    @property
    def label_names(self) -> dict[str, str]:
        return {str(step["id"]): step["name"] for step in self.steps}

    def check_labels(self, metadata):
        recorded = metadata.get("label_names")
        if recorded is not None and recorded != self.label_names:
            raise ValueError("Action names differ from the recorded labels. Select the matching project or retrain.")

    @property
    def step_ids(self) -> set[int]:
        return {step["id"] for step in self.steps}


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value.strip()


def check_regions(regions) -> dict:
    """Named areas of the fixed camera image, normalised x0, y0, x1, y1."""
    if not isinstance(regions, dict):
        raise ValueError("regions must map names to [x0, y0, x1, y1]")
    out = {}
    for name, box in regions.items():
        _text(name, "region name")
        ok = (isinstance(box, (list, tuple)) and len(box) == 4
              and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box))
        if not ok or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError(f"region {name!r} must be [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        out[name] = tuple(float(v) for v in box)
    check_unique_names(list(out), "region")
    return out


def load_project(path: str | Path) -> Project:
    path = Path(path).resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("expected a JSON object")
        project_id = _text(raw.get("id"), "id")
        name = _text(raw.get("name"), "name")
        library = raw.get("library")
        if library not in (None, "bas", "transfer", "carry"):
            raise ValueError("Unknown action library")
        if library and "checkpoint" in raw:
            raise ValueError("Select a library or a trained project checkpoint")
        checkpoint = BAS_CHECKPOINT if library else path.parent / _text(raw.get("checkpoint"), "checkpoint")
        if library == "transfer":
            checkpoint = TRANSFER_CHECKPOINT
        carry = None
        if library == "carry":
            objects = raw.get("objects")
            if not isinstance(objects, list) or not objects:
                raise ValueError("objects must be a nonempty list of names")
            objects = [_text(o, "objects") for o in objects]
            check_unique_names(objects, "object")
            regions = check_regions(raw.get("regions", {}))
            checkpoint = (path.parent / _text(raw.get("detector"), "detector")).resolve()
            if not checkpoint.is_relative_to(path.parent):
                raise ValueError("detector must name a file inside the project's folder (the weights are unpickled)")
            carry = {"objects": tuple(objects), "regions": regions, "detector": checkpoint}
        if checkpoint.suffix != ".pt":
            raise ValueError("checkpoint must name the activity classifier's .pt file")

        steps = raw.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a nonempty ordered list")
        seen = set()
        normalized = []
        for index, step in enumerate(steps, start=1):
            prefix = f"steps[{index - 1}]"
            step_id = step.get("id") if isinstance(step, dict) else None
            if type(step_id) is not int or step_id < 1 or step_id in seen:
                raise ValueError(f"{prefix}.id must be a unique positive integer")
            seen.add(step_id)
            name_of_step = _text(step.get("name"), f"{prefix}.name")
            entry = {"id": step_id, "name": name_of_step, "number": index}
            if "voice_cue" in step:
                entry["voice_cue"] = _text(step["voice_cue"], f"{prefix}.voice_cue")
            if "required_objects" in step:
                objects = step["required_objects"]
                if not isinstance(objects, list):
                    raise ValueError(f"{prefix}.required_objects must be a list of names")
                entry["required_objects"] = [_text(obj, f"{prefix}.required_objects") for obj in objects]
            if library:
                if library == "transfer":
                    action = transfer_action(name_of_step)
                    objects = [action.split("_")[1] + "_box"]
                    if step.get("action", action) != action or entry.get("required_objects",objects) != objects:
                        raise ValueError("Transfer instruction does not match the requested evidence")
                    entry.update(action=action, required_objects=objects)
                    if action.startswith("check_"):
                        entry.setdefault("voice_cue", name_of_step + ". Turn it, pause, then turn it back.")
                elif library == "carry":
                    found = carry_step(name_of_step, carry["objects"], carry["regions"])
                    if step.get("action", found["action"]) != found["action"]:
                        raise ValueError("Instruction does not match the requested evidence")
                    entry.update(found)
                    if found["action"] == "manual":
                        entry["manual"] = True
                        entry["voice_cue"] = f"Step {entry['number']}. {name_of_step}. Confirm manually when done."
                    else:
                        entry["required_objects"] = [found["object"]]
                else:
                    bind_action(entry, step.get("action"))
                if normalized and "action" in entry and entry["action"] == normalized[-1].get("action") and library != "carry":
                    raise ValueError("Use crew confirmation for consecutive repeats of the same action")
            elif "action" in step:
                raise ValueError("Action mappings require the BAS library")
            normalized.append(entry)

        voice = raw.get("voice", {})
        if not isinstance(voice, dict):
            raise ValueError("voice must be an object")
        enabled = voice.get("enabled", VOICE_ENABLED)
        if type(enabled) is not bool:
            raise ValueError("voice.enabled must be true or false")
        interval = voice.get("reminder_seconds", VOICE_REMINDER_INTERVAL_SEC)
        if type(interval) not in (int, float) or not math.isfinite(interval) or interval < 0:
            raise ValueError("voice.reminder_seconds must be a finite, nonnegative number")
        system_voice = _text(voice["system_voice"], "voice.system_voice") if "system_voice" in voice else None
        if "piper_model" in voice:
            raise ValueError("voice.piper_model is not supported any more. Remove it to use the bundled voice, "
                             "or name an installed one in voice.system_voice")
        if library == "carry":
            check_carry_order(normalized)
            threshold = raw.get("threshold", 0.5)
            if type(threshold) not in (int, float) or not 0 < threshold <= 1:
                raise ValueError("threshold must be between 0 and 1")
            carry["threshold"] = float(threshold)
        return Project(project_id, name, tuple(normalized), checkpoint, enabled, interval, system_voice, library, carry)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Project {path}: {exc}") from exc
