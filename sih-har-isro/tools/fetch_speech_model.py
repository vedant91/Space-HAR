"""
Download the model that turns speech into text, once: small-streaming-en of Moonshine Voice, 142 MB, MIT licence. After
that the crew can talk to the program without the internet (docs/monitor.md).

    pip install moonshine-voice==0.1.6
    python tools/fetch_speech_model.py
"""
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.voice_input import MODEL

SOURCE = "https://download.moonshine.ai/model/small-streaming-en/quantized_26_11_02/"
FILES = {                                     # as they were tested. encoder.ort comes last: with it the model counts as there
    "adapter.ort": "100d4806a3ba19b739fa9ae5c952e4d5267983090eea4a085e08d3e0bfd6875b",
    "cross_kv.ort": "aa0ed033b7065ef744c36dce00228c708b43f2f2410e8ec782a960105c8595f7",
    "decoder_kv.ort": "e4fae3869851b861177b5e1619c77ec9262365b2747ec322298d11753e88b38d",
    "frontend.model.ort": "4a8d5ef7e99a5e3011dbf09ffac4176056587f2aec20f885d606b9f55fbed408",
    "frontend.weights.ort": "5379f3dfebe849c6cbacf84f0aa7441956f9572efe1720d44aa267e7dff93056",
    "streaming_config.json": "26f02b6afb22d60871a5efd85c3d38e569cc0ddb6c5eb6e93d3260152ae8a47a",
    "tokenizer.bin": "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d",
    "encoder.ort": "f61486dc7b017cee99196366dcc977a173f45f2f387b0b7977695d0f0565d234"}


def main():
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, wanted in FILES.items():
        target = MODEL / name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == wanted:
            continue
        print(f"Downloading {name}", flush=True)
        request = urllib.request.Request(SOURCE + name, headers={"User-Agent": "fetch_speech_model"})     # Python's own is refused
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                content = answer.read()
        except (OSError, HTTPException) as exc:
            sys.exit(f"{name} could not be downloaded: {exc}. Run this again to go on.")
        if sha256(content).hexdigest() != wanted:
            sys.exit(f"{name} is not the file that was tested. It was not kept.")
        part = target.with_suffix(".part")
        try:
            part.write_bytes(content)
            part.replace(target)
        except OSError as exc:
            part.unlink(missing_ok=True)
            sys.exit(f"{name} could not be saved: {exc}")
    print(f"The speech model is in {MODEL}")


if __name__ == "__main__":
    main()
