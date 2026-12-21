"""Offline procedure authoring. Each line becomes one ordered checklist item."""
import json
import subprocess
import sys
from pathlib import Path

from PyQt6.QtCore import QSaveFile, QIODevice
from PyQt6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout,
                             QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit,
                             QPushButton, QVBoxLayout)

from config.procedure import make_carry_procedure, make_procedure, parse_region_lines, TRANSFER_LINES


class ProjectSetup(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Space-HAR · Set up a project")
        self.resize(660, 550)
        self.saved = None
        self.run_after_save = False
        self.name = QLineEdit("Payload transfer")
        self.instructions = QPlainTextEdit("Pick up the red box\nExamine the red box\nVerify the seal is intact\nThrow the red box into the designated net\nPick up the white box")
        self.transfer = QCheckBox("Automatic red and white transfers · requires box and glove markers")
        self.transfer_text = TRANSFER_LINES
        self.custom = QCheckBox("Train a new activity model from labelled recordings")
        self.carry = QCheckBox("Named objects and regions · pick, move and place anything you can label")
        self.objects = QPlainTextEdit("laptop")
        self.objects.setMaximumHeight(60)
        self.regions = QPlainTextEdit("rack a: 0.10 0.40 0.40 0.70\nrack b: 0.60 0.40 0.90 0.70")
        self.regions.setMaximumHeight(60)
        self.draw = QPushButton("Draw regions on an image…")
        self.carry_box = [QLabel("Objects · one name per line"), self.objects,
                          QLabel("Regions · name: x0 y0 x1 y1, fractions of the fixed camera image"), self.regions, self.draw]
        self.voice = QCheckBox("Speak each instruction and correction offline")
        self.voice.setChecked(True)
        self.preview = QListWidget()
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.run = QPushButton("Save and start")
        save = QPushButton("Save project")
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(QLabel("Project name"))
        layout.addWidget(self.name)
        layout.addWidget(QLabel("Instructions in order · one action per line"))
        layout.addWidget(self.instructions)
        helper = QLabel("Recognized phrases include Approach main box, Open main box, and Pick up, Examine or Place the red or yellow box. Use a separate line for any check the crew must verify.")
        helper.setWordWrap(True)
        layout.addWidget(helper)
        self.helper = helper
        layout.addWidget(self.transfer)
        layout.addWidget(self.custom)
        layout.addWidget(self.carry)
        for widget in self.carry_box:
            widget.hide()
            layout.addWidget(widget)
        layout.addWidget(self.voice)
        layout.addWidget(QLabel("How each step will be confirmed"))
        layout.addWidget(self.preview)
        layout.addWidget(self.details)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(save)
        buttons.addWidget(self.run)
        layout.addLayout(buttons)
        self.name.textChanged.connect(self.refresh)
        self.instructions.textChanged.connect(self.refresh)
        self.transfer.toggled.connect(self.switch_transfer)
        self.carry.toggled.connect(self.switch_carry)
        self.objects.textChanged.connect(self.refresh)
        self.regions.textChanged.connect(self.refresh)
        self.draw.clicked.connect(self.draw_regions)
        self.custom.toggled.connect(self.transfer.setDisabled)
        self.custom.toggled.connect(self.refresh)
        save.clicked.connect(lambda: self.save(False))
        self.run.clicked.connect(lambda: self.save(True))
        self.refresh()

    def switch_transfer(self, enabled):
        self.custom.setDisabled(enabled)
        self.helper.setHidden(enabled)
        old = self.instructions.toPlainText()
        self.instructions.setPlainText(self.transfer_text)
        self.transfer_text = old
        self.refresh()

    def switch_carry(self, enabled):
        for widget in self.carry_box:
            widget.setVisible(enabled)
        for other in (self.transfer, self.custom):
            other.setDisabled(enabled)
        self.helper.setHidden(enabled)
        self.refresh()

    def draw_regions(self):
        image, _ = QFileDialog.getOpenFileName(self, "A still from the fixed camera", "", "Images (*.jpg *.jpeg *.png)")
        if not image:
            return
        tool = Path(__file__).resolve().parents[1] / "tools" / "draw_regions.py"
        done = subprocess.run([sys.executable, str(tool), image], capture_output=True, text=True)
        if done.returncode:
            QMessageBox.warning(self, "No regions drawn", (done.stderr or done.stdout).strip()[-300:] or "Nothing was saved.")
            return
        drawn = json.loads(done.stdout.strip().splitlines()[-1])
        self.regions.setPlainText("\n".join(f"{name}: " + " ".join(f"{v:.3f}" for v in box) for name, box in drawn.items()))

    def procedure(self):
        if self.carry.isChecked():
            return make_carry_procedure(self.name.text(), self.instructions.toPlainText(), self.objects.toPlainText().splitlines(),
                                        parse_region_lines(self.regions.toPlainText()), self.voice.isChecked())
        return make_procedure(self.name.text(), self.instructions.toPlainText(),
                              self.voice.isChecked(), self.custom.isChecked(), self.transfer.isChecked())

    def refresh(self):
        self.preview.clear()
        self.run.setEnabled(False)
        try:
            data = self.procedure()
        except ValueError as exc:
            self.preview.addItem(str(exc))
            return
        for step in data["steps"]:
            if self.carry.isChecked():
                method = ("Crew confirmation" if step["action"] == "manual"
                          else "Camera · " + step["action"].replace(":", " ") + (f" from {step['from']}" if "from" in step else "")
                          + (f" into {step['to']}" if "to" in step else ""))
            elif self.custom.isChecked():
                method = "Training required"
            elif step["action"] == "manual":
                method = "Crew confirmation"
            else:
                method = "Camera · gesture and object"
            self.preview.addItem(f"{step['id']}. {step['name']}   —   {method}")
        if self.carry.isChecked():
            self.details.setText("Pick is a hand on the object while it leaves where it rested; move is one object size of travel; place is the object at rest in the named region. After saving, label about 50 frames per object (tools/label_objects.py) and train the detector (tools/train_objects.py), then start the project. Sentences the camera cannot judge stay crew-confirmed.")
        elif self.transfer.isChecked():
            self.details.setText("Use markers 11 (red), 12 (white) and 13 (glove). Check means turn, pause and return. Throw verifies release and travel only.")
        elif self.custom.isChecked():
            self.details.setText("Save first, then record and label each action. The model learns gestures from recordings. New object colors need detector training.")
        else:
            self.details.setText("Green records a recognized action or a crew confirmation. Examining a box only detects a gesture. List the inspection result separately.")
        self.run.setEnabled(not (self.custom.isChecked() or self.carry.isChecked()))

    def save(self, run):
        try:
            data = self.procedure()
            base = Path(__file__).resolve().parents[1] / "projects"
            suggested = base / (data["id"] + ".json")
            if suggested.exists():
                suggested = base / (data["id"] + "-copy.json")
            path, _ = QFileDialog.getSaveFileName(self, "Save project", str(suggested), "Project (*.json)")
            if not path:
                return
            target = QSaveFile(path)
            payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()
            if not target.open(QIODevice.OpenModeFlag.WriteOnly) or target.write(payload) != len(payload) or not target.commit():
                raise OSError(target.errorString())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot save project", str(exc))
            return
        self.saved = Path(path)
        self.run_after_save = run
        self.accept()


def setup():
    dialog = ProjectSetup()
    dialog.exec()
    if dialog.saved:
        print(f"Saved project to {dialog.saved}")
    return dialog.saved if dialog.run_after_save else None
