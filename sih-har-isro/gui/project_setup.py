"""Offline procedure authoring. Each line becomes one ordered checklist item."""
import json
from pathlib import Path

from PyQt6.QtCore import QSaveFile, QIODevice
from PyQt6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout,
                             QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit,
                             QPushButton, QVBoxLayout)

from config.procedure import make_procedure, TRANSFER_LINES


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

    def procedure(self):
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
            if self.custom.isChecked():
                method = "Training required"
            elif step["action"] == "manual":
                method = "Crew confirmation"
            else:
                method = "Camera · gesture and object"
            self.preview.addItem(f"{step['id']}. {step['name']}   —   {method}")
        if self.transfer.isChecked():
            self.details.setText("Use markers 11 (red), 12 (white) and 13 (glove). Check means turn, pause and return. Throw verifies release and travel only.")
        elif self.custom.isChecked():
            self.details.setText("Save first, then record and label each action. The model learns gestures from recordings. New object colors need detector training.")
        else:
            self.details.setText("Green records a recognized action or a crew confirmation. Examining a box only detects a gesture. List the inspection result separately.")
        self.run.setEnabled(not self.custom.isChecked())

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
