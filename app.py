"""
Language Recognizer - Gradio demo
=================================
Speak (or upload a recording) and the fine-tuned wav2vec2 model predicts which of
5 languages it is: English, Arabic, Hebrew, Spanish or Mandarin.

Two ways to run it:
  * Google Colab: see demo_colab.md (mounts Google Drive and loads the saved model
    from /content/drive/MyDrive/lang_id/model).
  * Locally / Hugging Face Space: set MODEL_PATH to a local folder or a Hub repo id,
    then run `python app.py`.

Optional: set COMPARE_SPEECHBRAIN=1 to also show the pretrained SpeechBrain
VoxLingua107 model's answer for comparison.
"""
import os

import gradio as gr
import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

MODEL_PATH = os.environ.get("MODEL_PATH", "/content/drive/MyDrive/lang_id/model")
COMPARE_SPEECHBRAIN = os.environ.get("COMPARE_SPEECHBRAIN", "0") == "1"

SR = 16000            # the model was trained on 16 kHz audio
MAX_SECONDS = 5       # training clips were cut to 5 seconds
L = SR * MAX_SECONDS
FLAGS = {"English": "🇺🇸", "Arabic": "🇪🇬", "Hebrew": "🇮🇱", "Spanish": "🇲🇽", "Mandarin": "🇨🇳"}

device = "cuda" if torch.cuda.is_available() else "cpu"
fe = AutoFeatureExtractor.from_pretrained(MODEL_PATH)
model = AutoModelForAudioClassification.from_pretrained(MODEL_PATH).to(device).eval()
id2label = {int(k): v for k, v in model.config.id2label.items()}

# ---------- optional: pretrained SpeechBrain model, for comparison only ----------
lid = None
if COMPARE_SPEECHBRAIN:
    from speechbrain.inference.classifiers import EncoderClassifier
    lid = EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa",
                                         savedir="/tmp/lid_voxlingua", run_opts={"device": device})
    SB_NAMES = {"English": "English", "Arabic": "Arabic", "Hebrew": "Hebrew",
                "Spanish": "Spanish", "Mandarin": "Chinese"}
    sb_ind2lab = lid.hparams.label_encoder.ind2lab
    SB_IDX = {ours: i for i, lab in sb_ind2lab.items() for ours, theirs in SB_NAMES.items()
              if lab.split(": ", 1)[-1] == theirs}


def preprocess(audio):
    """Same steps as in training: trim silence (keep at least 1 s)."""
    trimmed, _ = librosa.effects.trim(audio, top_db=30)
    if len(trimmed) >= SR:
        audio = trimmed
    return audio


def windows(audio):
    """Cut long recordings into 5-second pieces (the length the model was trained on).
    The last piece is kept only if it is at least 1 second long."""
    if len(audio) <= L:
        return [audio]
    parts = [audio[s:s + L] for s in range(0, len(audio), L)]
    return [p for p in parts if len(p) >= SR] or [audio[:L]]


@torch.no_grad()
def predict_finetuned(audio):
    probs = []
    for w in windows(audio):
        inp = fe(w, sampling_rate=SR, return_tensors="pt").to(device)
        probs.append(torch.softmax(model(**inp).logits, dim=-1)[0].cpu())
    p = torch.stack(probs).mean(0)          # average over the 5-second windows
    return {id2label[i]: float(p[i]) for i in range(len(p))}, len(probs)


@torch.no_grad()
def predict_speechbrain(audio):
    sig = torch.tensor(audio[:SR * 30], dtype=torch.float32).unsqueeze(0)
    logp = lid.classify_batch(sig)[0][0].cpu()
    names = list(SB_IDX)
    p5 = torch.softmax(logp[[SB_IDX[n] for n in names]], dim=0)
    best = names[int(p5.argmax())]
    return f"{best} ({float(p5.max()):.0%})"


def recognize(mic, upload):
    path = mic or upload
    if path is None:
        return None, "⚠️ Record with the microphone or upload an audio file first."
    audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = preprocess(audio)
    if len(audio) < SR * 0.5:
        return None, "⚠️ The recording is too short or too quiet. Try again (5-10 seconds works best)."
    probs, n = predict_finetuned(audio)
    best = max(probs, key=probs.get)
    text = (f"## {FLAGS.get(best, '')} {best}  ({probs[best]:.1%})\n"
            f"Audio used: {len(audio) / SR:.1f} s, analysed in {n} window(s) of up to {MAX_SECONDS} s.")
    if lid is not None:
        text += f"\n\nPretrained SpeechBrain model (comparison): {predict_speechbrain(audio)}"
    return probs, text


with gr.Blocks(title="Language Recognizer") as demo:
    gr.Markdown("# 🎙️ Language Recognizer\n"
                "Say a sentence in **English, Arabic, Hebrew, Spanish or Mandarin** and the model "
                "will guess the language. 5-10 seconds of clear speech works best.")
    with gr.Row():
        with gr.Column():
            mic = gr.Audio(sources=["microphone"], type="filepath", label="Record")
            upload = gr.Audio(sources=["upload"], type="filepath", label="…or upload a file")
            btn = gr.Button("Recognize language", variant="primary")
        with gr.Column():
            result = gr.Markdown()
            bars = gr.Label(num_top_classes=5, label="Probability per language")
    btn.click(recognize, inputs=[mic, upload], outputs=[bars, result])
    mic.stop_recording(recognize, inputs=[mic, upload], outputs=[bars, result])

if __name__ == "__main__":
    # share=True prints a public link (valid for 72 hours) - handy in Colab and for the teacher
    demo.launch(share=os.environ.get("SHARE", "1") == "1")
