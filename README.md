# 🎙️ Language Recognizer – Spoken Language Identification

[עברית](README.he.md) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jonathangada09-sys/language-recognizer/blob/main/languageRecognizer.ipynb)

Record a few seconds of speech and a **wav2vec2 model that I fine-tuned** tells you which of five languages is being spoken:

| 🇺🇸 English | 🇪🇬 Arabic | 🇮🇱 Hebrew | 🇲🇽 Spanish | 🇨🇳 Mandarin |
|---|---|---|---|---|

**Result: 99.6% accuracy** on 750 validation clips the model never trained on.

---

## Table of contents
1. [About the project](#about-the-project)
2. [How it works](#how-it-works)
3. [Dataset](#dataset)
4. [Model and training](#model-and-training)
5. [Results](#results)
6. [Demo](#demo)
7. [How to run it](#how-to-run-it)
8. [Presentation](#presentation)
9. [Project structure](#project-structure)
10. [Limitations and future work](#limitations-and-future-work)
11. [Credits](#credits)

---

## About the project

The goal is a system that listens to a short recording of someone speaking and recognizes **which language** they are speaking, without understanding the words.
Language identification is the first step in many speech products: a voice assistant or an automatic subtitle system has to know the language before it can transcribe or translate.

The project covers the whole machine-learning pipeline:
data → preprocessing and augmentation → fine-tuning a pretrained model → evaluation → a live demo with a microphone.

## How it works

```
 🎤 audio ──► 16 kHz mono ──► trim silence ──► 5-second windows ──► my fine-tuned wav2vec2 XLS-R ──► 5 probabilities ──► answer
```

1. **Audio in** – a microphone recording or an audio file.
2. **Preprocessing** – converted to mono 16 kHz, silence at the start and end trimmed (`librosa.effects.trim`, `top_db=30`).
3. **Model** – the waveform goes into the fine-tuned wav2vec2 XLS-R network with a classification head. Long recordings are cut into 5-second windows and the probabilities are averaged.
4. **Output** – a probability for each of the 5 languages; the highest one is the answer.

The answer always comes from my fine-tuned model. The demo can optionally show a ready-made pretrained model (SpeechBrain VoxLingua107) in a small line underneath, **for comparison only**.

## Dataset

**[FLEURS](https://huggingface.co/datasets/google/fleurs)** by Google: read sentences in 102 languages, recorded by many different speakers.

| Language | FLEURS config | Train clips | Validation clips |
|---|---|---|---|
| English | `en_us` | 800 | 150 |
| Arabic (Egyptian) | `ar_eg` | 800 | 150 |
| Hebrew | `he_il` | 800 | 150 |
| Spanish (Latin America) | `es_419` | 800 | 150 |
| Mandarin (Simplified) | `cmn_hans_cn` | 800 | 150 |
| **Total** | | **4,000** | **750** |

Clips are chosen randomly (`seed=42`). Training and validation come from different FLEURS splits, so the model is evaluated on recordings it never saw.

### Preprocessing and augmentation
- Resampled to **16 kHz**, the rate wav2vec2 expects.
- **Silence trimming** with `top_db=30`, only if at least 1 second of audio remains.
- **5-second clips**: a random window in training, the centre window in validation.
- **Noise augmentation**: half of the training clips get random noise (0.2%–2% of the clip's peak), so the model copes better with real microphones.
- The same trimming is used in the demo, so training and real use see the same kind of audio.

## Model and training

| Setting | Value |
|---|---|
| Base model | [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) – 300M parameters, pretrained without labels on 436k hours of speech in 128 languages |
| Head | `AutoModelForAudioClassification`: pooling + linear layer with 5 outputs |
| Frozen | the CNN feature encoder (`model.freeze_feature_encoder()`) |
| Epochs | 4 |
| Learning rate | 5e-5 |
| Batch size | 4 × 4 gradient-accumulation steps = 16 |
| Precision | fp16 on a Colab T4 GPU |
| Model selection | best validation accuracy |

**Why wav2vec2 XLS-R?** It already learned general features of human speech in many languages. That is why 800 labeled clips per language are enough: it is only fine-tuned for this task instead of trained from zero (**transfer learning**).

The trained model, the training log and the validation predictions are saved to Google Drive, so the notebook skips training on later runs (unless `FORCE_RETRAIN = True`).

## Results

Validation set: 750 clips, 150 per language.

| Metric | Value |
|---|---|
| **Accuracy** | **99.6%** (747 / 750) |
| Errors | 3, all between Hebrew and Arabic |
| Accuracy per epoch | 87.5% → 99.6% → 99.5% → 99.6% |

| Language | Correct |
|---|---|
| English | 150 / 150 |
| Arabic | 149 / 150 (1 predicted as Hebrew) |
| Hebrew | 148 / 150 (2 predicted as Arabic) |
| Spanish | 150 / 150 |
| Mandarin | 150 / 150 |

The only confusion is between **Hebrew and Arabic**, which makes sense: both are Semitic languages with similar sounds.

### Confusion matrix
![Confusion matrix](images/confusion_matrix.png)

### Training curves
![Training loss and validation accuracy](images/training_curves.png)

The training loss is higher than the validation loss because the training clips get random noise and random crops, and the validation clips don't.

## Demo

**Cell 7 – live demo (Gradio).** Record with the microphone **or upload an audio file** (wav, mp3, m4a…), and see the detected language with a probability bar for every language. It also prints a public `*.gradio.live` link that works on a phone or any computer for 72 hours. The cell doesn't block, so you can run cell 8 while the demo is open.

**Cell 8 – diagnostic.** Tests the model on FLEURS *test* clips (never used in training) and on your last recording, to check whether a wrong answer comes from the audio or from the model.

`app.py` is the same web demo as a standalone script for running on your own computer.

## How to run it

### In Google Colab
1. Click **Open in Colab** at the top.
2. **Runtime → Change runtime type → T4 GPU**.
3. Run cells 1–6. The first run downloads FLEURS and trains the model, then saves it to `MyDrive/lang_id/model`. Later runs skip training.
4. Run cell 7 for the live demo, and cell 8 for the extra test.

### On your own computer
```bash
pip install -r requirements.txt
MODEL_PATH=/path/to/lang_id/model SHARE=0 python app.py
# open http://127.0.0.1:7860
```
`MODEL_PATH` is the folder with the trained model (download it from `MyDrive/lang_id/model`).
The model files are not in this repository because they are too large (over 1 GB).

## Presentation

The slides for presenting the project (in Hebrew): [presentation.pdf](presentation.pdf)

## Project structure

```
├── languageRecognizer.ipynb   # the full notebook: data, training, evaluation, demos
├── app.py                     # standalone Gradio web demo
├── requirements.txt           # packages for app.py
├── images/                    # result figures used in this README
├── presentation.pdf           # the slides (Hebrew)
├── README.md                  # English
└── README.he.md               # Hebrew
```

| Cell | What it does |
|---|---|
| 1 | Install libraries |
| 2 | Settings: languages, sample counts, clip length, Google Drive paths |
| 3 | Download FLEURS, preprocess, fine-tune and save the model (only if no saved model exists) |
| 4 | Load the saved model |
| 5 | Accuracy, precision, recall, F1, classification report, confusion matrix |
| 6 | Training loss and validation accuracy graphs |
| 7 | Live demo: record or upload a file, public link |
| 8 | Diagnostic on unseen test clips and on the last recording |

## Limitations and future work
- **Only 5 languages.** Any other language is still forced into one of the five.
- **Read speech.** FLEURS is people reading sentences in fairly quiet conditions; spontaneous speech, accents, background noise and cheap microphones are harder.
- **One Arabic dialect and one Spanish variety** (Egyptian Arabic, Latin American Spanish).
- **Short clips.** The model sees at most 5 seconds at a time.

Ideas: more languages and more data, realistic microphone and room-echo augmentation, an "unknown language" class, and a smaller model that runs on a phone.

## Credits
- Dataset: [FLEURS](https://huggingface.co/datasets/google/fleurs) – Google
- Base model: [wav2vec2 XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) – Meta AI
- Comparison model (optional): [SpeechBrain VoxLingua107 ECAPA](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa)
- Libraries: 🤗 Transformers & Datasets, PyTorch, librosa, scikit-learn, Gradio
