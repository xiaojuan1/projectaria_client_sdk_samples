import sys
import numpy as np
import whisper
import pickle

# ---- VERY IMPORTANT: 启动信号 ----
print("Whisper worker started...", flush=True)

model = whisper.load_model("base")
sr = 16000
window_size = 5 * sr


def transcribe(data):
    result = model.transcribe(data, fp16=False, language="zh")
    print("\n🔥 Whisper:", result["text"], flush=True)


while True:
    raw = sys.stdin.buffer.readline()
    if not raw:
        break

    chunk = pickle.loads(raw)

    if chunk is None:
        break

    transcribe(chunk)
