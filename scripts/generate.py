import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

text = os.environ.get("VOICE_TEXT", "Teste de narração em português brasileiro.")
voice = os.environ.get("VOICE_NAME", "pm_alex")
speed = float(os.environ.get("VOICE_SPEED", "1.12"))

started = time.time()
pipeline = KPipeline(lang_code="p")
chunks = [audio for _, _, audio in pipeline(text, voice=voice, speed=speed)]
if not chunks:
    raise RuntimeError("Nenhum áudio foi gerado")

audio = np.concatenate(chunks)
output = Path("outputs/voice.wav")
output.parent.mkdir(parents=True, exist_ok=True)
sf.write(output, audio, 24000)
report = {
    "engine": "Kokoro-82M",
    "license": "Apache-2.0",
    "language": "pt-BR",
    "voice": voice,
    "speed": speed,
    "duration_seconds": round(len(audio) / 24000, 2),
    "generation_seconds": round(time.time() - started, 2),
}
Path("outputs/report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(report, ensure_ascii=False, indent=2))
