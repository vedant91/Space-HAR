# The bundled voice

American English, eight speakers, spoken on this machine. Nothing is sent anywhere.

| Part | From [`oddadmix/micro-voca-english`](https://huggingface.co/oddadmix/micro-voca-english), revision `6656fde3` | Licence |
|---|---|---|
| `model.onnx` | `onnx/model.onnx`: 2.29 million weights, sound at 24 kHz | Apache 2.0 ([text](../../third_party/dizione/LICENSE)) |
| `phonemizer/` | `phonemizer/`: how words are pronounced | [CMU Pronouncing Dictionary](phonemizer/LICENSE.cmudict), [homograph data](phonemizer/LICENSE.homograph-data) |
| [`third_party/dizione/`](../../third_party/dizione) | `code/dizione/`: turns text into sounds, plain Python and NumPy | Apache 2.0 ([text](../../third_party/dizione/LICENSE)) |

Two things differ from the original. `third_party/dizione/data/units.txt` ends with the laboratory units we added: without
them "5 µL" was read "five l" and "10 mM" "ten millimeters". Add yours there. The reader's command line, `__main__.py`,
is left out.

`VOICE_NUMBER` in [`config/experiment_config.py`](../../config/experiment_config.py) picks the speaker.
How a project uses another voice or language: [Choose the voice](../../docs/project-setup.md#choose-the-voice).
