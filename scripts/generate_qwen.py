import json
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

TEXT = os.environ.get(
    "VOICE_TEXT",
    "Nessa cidade, Teco encontrou uma porta que ninguém devia abrir. "
    "Atrás dela, cada passo apagava uma luz. "
    "E quando a última luz sumiu, ele percebeu: "
    "o caminho de volta também tinha desaparecido.",
)

INSTRUCTIONS = [
    (
        "A",
        "Original Brazilian Portuguese male animated-story narrator in his late twenties. "
        "Warm, clear, youthful baritone-tenor voice with strong presence, fast energetic pace, "
        "natural suspense, expressive emphasis and short dramatic pauses. Native Brazilian "
        "pronunciation, clean diction, no foreign accent, never robotic and never shouting.",
    ),
    (
        "B",
        "Original Brazilian Portuguese male narrator in his early thirties. Slightly deeper, "
        "confident and cinematic voice, clear and expressive, with controlled tension, "
        "fast storytelling pace, dramatic pauses before revelations and native Brazilian "
        "pronunciation. Natural human delivery, not an announcer and not a robot.",
    ),
]

torch.set_num_threads(4)
torch.manual_seed(17012026)

started = time.time()
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cpu",
    dtype=torch.float32,
    attn_implementation="sdpa",
)
loaded = time.time()

wavs, sample_rate = model.generate_voice_design(
    text=[TEXT, TEXT],
    language=["Portuguese", "Portuguese"],
    instruct=[item[1] for item in INSTRUCTIONS],
)

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)
variants = []
for (label, instruction), wav in zip(INSTRUCTIONS, wavs):
    path = output_dir / f"voice-qwen-{label.lower()}.wav"
    sf.write(path, wav, sample_rate)
    variants.append(
        {
            "variant": label,
            "instruction": instruction,
            "duration_seconds": round(len(wav) / sample_rate, 2),
            "output": str(path),
        }
    )

report = {
    "engine": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "license": "Apache-2.0",
    "language": "Portuguese",
    "device": "cpu",
    "dtype": "float32",
    "text": TEXT,
    "model_load_seconds": round(loaded - started, 2),
    "generation_seconds": round(time.time() - loaded, 2),
    "total_seconds": round(time.time() - started, 2),
    "sample_rate": sample_rate,
    "variants": variants,
}
(output_dir / "report-qwen.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(report, ensure_ascii=False, indent=2))
