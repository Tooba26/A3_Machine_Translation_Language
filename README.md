# English → Khowar Neural Machine Translation

Machine translation from **English** into **Khowar** (کھوار), a low-resource Indo-Aryan language spoken by roughly 400,000 people, mainly in the Chitral district of northern Pakistan. Khowar has almost no digital text and no public parallel corpus, so this project:

1. **builds a parallel corpus** by parsing a bilingual Khowar–English dictionary,
2. **trains Seq2Seq Transformers from scratch** with three different attention mechanisms (General, Multiplicative, Additive) and compares them,
3. **fine-tunes Meta's NLLB-200 (600M)** as a transfer-learning model,
4. measures every model against two simple baselines, and
5. serves all models through a **FastAPI + React web app**.

🤗 **Fine-tuned model on Hugging Face:** [`ToobiBabe/nllb-200-khowar`](https://huggingface.co/ToobiBabe/nllb-200-khowar)

> Course: Natural Language Understanding, Assignment 3 (Machine Translation + Attention)

---

## Contents
- [Demo](#-demo)
- [Tech stack](#-tech-stack)
- [Project structure](#-project-structure)
- [Dataset: how it was built](#-dataset-how-it-was-built)
- [Models](#-models)
- [Training setup and hyperparameter sweep](#-training-setup-and-hyperparameter-sweep)
- [Results](#-results)
- [Model predictions](#-model-predictions)
- [Attention maps](#-attention-maps)
- [Web application](#-web-application)
- [How to run](#-how-to-run)
- [v1 (original notebooks)](#-v1-original-notebooks)
- [Limitations and future work](#-limitations-and-future-work)
- [Acknowledgements](#-acknowledgements)

---

## 🎬 Demo

**Narrated video walkthrough** (dataset → models → results → live app):
[`demo/Khowar_MT_Demo.mp4`](demo/Khowar_MT_Demo.mp4)

![Demo preview](demo/demo_preview.gif)

v1 web-app demo (original assignment submission): [Google Drive](https://drive.google.com/file/d/1lyTjEigjlJexpLgjGYqHalc86TtbPRep/view?usp=sharing)

| Home | Translation result |
|---|---|
| ![Home page](reports/figures/app/home.jpg) | ![Translation](reports/figures/app/translate_1.jpg) |

---

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| Language / runtime | Python 3.12, Node.js |
| Deep learning | **PyTorch 2.2** (CUDA), custom Seq2Seq Transformer |
| Transfer learning | **Hugging Face Transformers**, `facebook/nllb-200-distilled-600M`, Adafactor, bf16 autocast, gradient checkpointing |
| Tokenization | **SentencePiece** (unigram, 1,000 pieces per language) |
| Data processing | pandas, NumPy, `python-docx`, regex/Unicode normalisation |
| Evaluation | **sacreBLEU** (BLEU, chrF++) |
| Retrieval / baselines | scikit-learn (TF-IDF char n-grams) |
| Visualisation | Matplotlib, `arabic-reshaper` + `python-bidi` (right-to-left Khowar text in plots) |
| Backend API | **FastAPI**, Uvicorn, Pydantic |
| Frontend | **React 19**, Material UI, Axios |
| Demo video | Playwright (screen recording), PIL (slides), pyttsx3 (narration), ffmpeg |
| v1 notebooks | NLTK, CAMeL Tools, TorchText |

---

## 📁 Project structure

```
├── pipeline/                  # v2 script pipeline
│   ├── build_dataset.py       # dictionary .docx  -> parallel corpus + splits
│   ├── text_norm.py           # Khowar / English normalisation (shared by train + API)
│   ├── model.py               # Seq2Seq Transformer, 3 attention scoring functions
│   ├── train.py               # train the from-scratch Transformers
│   ├── sweep.py               # 16-config hyper-parameter grid search
│   ├── finetune_nllb.py       # fine-tune NLLB-200 (transfer learning)
│   ├── inference.py           # greedy / beam search decoding
│   └── evaluate.py            # BLEU / chrF++, baselines, figures
├── app/
│   ├── app.py                 # FastAPI backend
│   └── frontend/              # React + Material UI frontend
├── data/
│   ├── raw/                   # v1 CSV + cleaned parallel corpus
│   └── processed/             # lexicon, sentences, train/valid/test, stats.json
├── models/v2/                 # trained Transformer checkpoints + SentencePiece models
├── reports/                   # metrics.json, logs, test predictions, figures
├── notebooks/v1/              # original assignment notebooks
├── demo/                      # demo video + the script that builds it
├── requirements.txt
└── run_demo.ps1               # starts backend + frontend
```

---

## 📚 Dataset: how it was built

### Source
There is no public English–Khowar parallel corpus. The data comes from **_A Digital Khowar–English Dictionary with Audio_ (first edition)**, which has ~1,000 headwords, and most entries include example sentences with English translations. The dictionary itself is not redistributed in this repo; please obtain it from its publisher.

### v1 → v2
The first version (`data/raw/KH_v1.csv`, 1,485 rows) read the **PDF line by line**. This caused systematic problems:

| Problem in v1 | Count |
|---|---|
| English sentences cut off where they wrapped to a new line | **463** |
| Khowar text with stray diacritic noise from PDF conversion | **11.7 %** of rows |
| Rows with a missing value | 8 |
| Romanisation and part-of-speech | lost |

![Khowar noise](reports/figures/khowar_noise.png)

### v2 pipeline (`pipeline/build_dataset.py`)
1. **Parse the `.docx` edition** as a stream of Arabic-script and Latin-script runs, and recover each entry's structure:
   ```
   HEADWORD  romanisation  POS  gloss (may wrap over lines)
     (1) Khowar example sentence
         English translation (may wrap over lines)
   ```
   Wrapped lines are merged back together, which fixes the truncated sentences.
2. **Normalise Khowar** (`text_norm.normalize_khowar`): remove stray harakat/diacritics, strip sense numbering like `)۱(`, collapse duplicated fragments from overlapping PDF text boxes, and unify Arabic/Persian code points (ي→ی, ك→ک) and zero-width characters. The same function runs on user input at inference time.
3. **Clean English**: fix spacing and quotes, and drop dictionary markers.
4. **Quality filters** on example sentences: at least 3 Arabic letters; English must start with a capital and end with `. ? !`; no Arabic script leaking into English; length 1–40 (Khowar) / 1–50 (English) tokens; English/Khowar length ratio between 0.25 and 6. **133 of 1,263** parsed sentences were dropped.
5. **Add lexicon pairs**: each dictionary sense (e.g. `to come` ↔ headword) becomes a short training pair.
6. **Leakage-free split**: pairs are bucketed by an MD5 hash of the English text, so a sentence that appears under several headwords never lands in two splits. Valid and test contain **only full sentences**, and lexicon pairs whose English matches a held-out sentence are removed.

### Final statistics (`data/processed/stats.json`)

| | Value |
|---|---|
| Lexicon entries | 1,009 (1,007 with POS) |
| Example sentence pairs kept | 1,130 |
| Total parallel pairs | 2,294 (1,165 lexicon + 1,129 sentence) |
| Train / Valid / Test | 2,059 / 128 / 107 |
| Sentence pairs in train | 894 |
| Mean sentence length | Khowar 4.3 tokens, English 7.5 tokens |
| Word vocabulary | Khowar 3,034, English 3,458 |
| Diacritic noise after cleaning | 0 % |

![Dataset overview](reports/figures/dataset_overview.png)

---

## 🧠 Models

### 1. Seq2Seq Transformer: three attention variants (`pipeline/model.py`)
A standard encoder–decoder Transformer whose **attention scoring function is swappable**. The chosen function is used in **every** attention block (encoder self-attention, decoder masked self-attention and cross-attention), so the three variants are genuinely different networks.

| Variant | Score function e(s, h) | Notes |
|---|---|---|
| **General** | `s · h / √d` | scaled dot product, no extra parameters |
| **Multiplicative** (Luong) | `s · (W h) / √d` | learnt bilinear matrix W |
| **Additive** (Bahdanau) | `vᵀ tanh(W₁h + W₂s)` | small feed-forward scorer |

Final config: 3 encoder + 3 decoder layers, hidden 256, 4 heads, feed-forward 512, dropout 0.1, ~4.8M parameters, SentencePiece vocab 1,000 per language.

### 2. NLLB-200 fine-tuned (`pipeline/finetune_nllb.py`)
- **Weights:** [huggingface.co/ToobiBabe/nllb-200-khowar](https://huggingface.co/ToobiBabe/nllb-200-khowar) (the model card includes usage code)
- Base: `facebook/nllb-200-distilled-600M` (615M params).
- NLLB has no Khowar, so the **Urdu code (`urd_Arab`)** is used for the target: same Perso-Arabic script and many shared loanwords.
- Four Khowar-specific letters missing from NLLB's tokenizer are **reversibly mapped** onto unused Pashto/Sindhi letters, then mapped back after decoding.
- Runs on a **6 GB GPU**: frozen 256k×1024 shared embedding (262M params), bf16 autocast, Adafactor, gradient checkpointing; 10 epochs (~28 min).

### 3. Baselines
- **Retrieval**: return the Khowar side of the most similar training English sentence (TF-IDF on character n-grams).
- **Lexicon**: word-by-word dictionary lookup.

---

## ⚙️ Training setup and hyperparameter sweep

| Setting | Value |
|---|---|
| Optimiser | AdamW (weight decay 1e-4), grad-clip 1.0 |
| LR schedule | ReduceLROnPlateau (×0.5, patience 5) |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch size | 32 |
| Early stopping | patience 15 on validation loss (best checkpoint kept) |
| Decoding | greedy and beam search (beam 5) |
| Seed | 42 |

**Sweep** (`pipeline/sweep.py`, `reports/sweep_results.json`): 16 configs for General attention, with layers ∈ {2, 3}, heads ∈ {4, 8}, dropout ∈ {0.1, 0.3} and lr ∈ {3e-4, 1e-3}. Configs were ranked **only on validation chrF++**; the test set was never used for selection.

| Rank | Layers | Heads | Dropout | LR | Valid PPL | Valid chrF++ |
|---|---|---|---|---|---|---|
| **1** | **3** | **4** | **0.1** | **3e-4** | **89.0** | **10.96** |
| 2 | 3 | 8 | 0.1 | 3e-4 | 92.2 | 10.39 |
| 3 | 2 | 8 | 0.1 | 3e-4 | 86.8 | 10.27 |
| 4 | 2 | 4 | 0.1 | 3e-4 | 89.2 | 10.02 |
| … | | | | | | |
| 16 | 3 | 4 | 0.1 | 1e-3 | 239.9 | 0.00 |

With lr 1e-3, every 3-layer model diverged. Lower dropout (0.1) consistently beat 0.3 on this small dataset.

---

## 📊 Results

### Test set (107 held-out sentences)

| Model | Params | Best epoch | Train PPL | Valid PPL | chrF++ (greedy) | chrF++ (beam 5) | BLEU (greedy) | ms / sentence |
|---|---|---|---|---|---|---|---|---|
| Transformer – General | 4.79M | 13 | 5.51 | **89.0** | 9.28 | 8.86 | 0.30 | **123** |
| Transformer – Multiplicative | 4.83M | 13 | 5.43 | 103.9 | 9.28 | 8.74 | 0.30 | 163 |
| Transformer – Additive | 4.86M | 10 | 10.94 | 100.2 | 8.30 | 7.78 | 0.27 | 181 |
| Retrieval baseline | – | – | – | – | 13.73 | – | 0.96 | – |
| Lexicon baseline | – | – | – | – | 15.01 | – | **1.95** | – |
| **NLLB-200 (600M) fine-tuned** | 615M | 10 | – | – | **22.30** | – | 1.45 | 235 |

Training time per Transformer was about 3.5 minutes on a 6 GB laptop GPU (6.8 / 7.5 / 8.1 s per epoch for General / Multiplicative / Additive).

![Test metrics](reports/figures/test_metrics.png)

### Learning curves
![Loss curves](reports/figures/loss_curves.png)

### NLLB-200 fine-tuning (validation)

| Epoch | 0 (zero-shot) | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|---|
| chrF++ | 8.15 | 10.63 | 17.53 | 20.22 | 21.48 | **23.11** |
| BLEU | 0.06 | 0.52 | 0.91 | 2.44 | 2.79 | 2.76 |

### Key findings
- **General attention is the best from-scratch variant.** It has the lowest validation perplexity (89.0), ties Multiplicative on chrF++, and is the fastest at training and inference because it adds no parameters. Additive is behind on every metric.
- **The extra parameters in Multiplicative and Additive attention don't help** with ~2k training pairs. They are harder to optimise and slightly overfit (Multiplicative reaches the lowest train PPL but a worse valid PPL).
- **All from-scratch Transformers lose to the simple baselines.** About 900 sentence pairs is too little to learn Khowar morphology and word order from scratch.
- **Transfer learning is the clear winner.** Fine-tuning NLLB-200 raises chrF++ from 8.15 (zero-shot) to 22.3 on test, and it is the only model that beats both baselines. Pre-training on Urdu-script text transfers well to Khowar.
- **BLEU is below 2 for every system**, because Khowar spelling varies and the references are short. **chrF++** (character n-grams) is the more informative metric here.
- Beam search slightly **lowers** chrF++ for the from-scratch models. They are poorly calibrated, so beam search favours short, generic outputs.

---

## 🔤 Model predictions

All 107 test predictions from every model: [`reports/test_predictions.csv`](reports/test_predictions.csv)

**Best NLLB outputs.** Close to the reference, often differing in a single word or in spacing:

| English | Reference Khowar | NLLB-200 (fine-tuned) | General | Multiplicative | Additive |
|---|---|---|---|---|---|
| I have come after eating my evening meal. | بوؤت ژوتی ہاتام۔ | ݰپیک ژوتی ہاتام۔ | گوردوغونیان۔ | مہژیبوئی۔ | مہ ڈینیان۔ |
| Who gives tea for two rupees?! | جوروپیا چائے کا دویان؟ | جو روپیا چائے کا دیتی اسور؟ | کا ا وا؟ | ہیہہ ا سران؟ | کیہ وا؟ |
| My radio is spoiled/broken. | مہ ریڈیو خراب بیتیشیر۔ | مہ ریڈیو ݰوؤ بیتیشیر۔ | ک ھو شون ݯ ھمیتائی۔ | مہمہ دش۔ | ا سپہیہ ت ھل بیتی شینی۔ |
| You didn't give the correct answer to the question. | سوالو صحیح جوابو نو پراؤ۔ | س سوالو صحیح جواب نو دیتائی۔ | موشو توریتائی۔ | رینیو نو پرائی۔ | اوا نوہ تہائی۔ |
| People are going toward the bazaar. | روئےبازاروتبینیان۔ | روئے بازاروژوناواؤبونیان۔ | شنیان۔ | ݰوکیتینیان۔ | ت ویلامان۔ |

**Typical outputs** (first rows of the test set):

| English | Reference Khowar | NLLB-200 | General | Multiplicative | Additive |
|---|---|---|---|---|---|
| The boys are swimming in the pond. | چھ ویورو۔ | ڈق چ ھتوتے ا سنی ڈک۔ | ڈق چھینیان۔ | ڈق چھینان ڈق ڈقانگانکانینیان۔ | پ ھتیپونیان۔ |
| Bring a nice smooth piece of wood. | جم ا شلیکدارو گناسانگیے۔ | ݰئیلی ا شلیک څنراوے۔ | انگینیان۔ | داران دار قی مت بوئی۔ | پ ھتیون بوئی۔ |
| Last night I felt cold. | چھ ویومہ ا ݰاکاریر۔ | دوݰ اوہتوئیتام۔ | ا شینہو ا ݰاک۔ | ا ݰاک۔ | اواتام۔ |
| I have come today. | اوا ہن ون گیتیاسوم۔ | ہنیکو اچی گونا گوݰیتام۔ | ہ نونوتام۔ | مہ ڈیکی۔ | ہیمان۔ |

The from-scratch models usually get the verb ending and some content words right (ڈق "boy", ا ݰاک "cold", ہ نون "today") but fail at full sentences. NLLB produces fluent, longer Khowar and often reproduces whole phrases.

---

## 🔍 Attention maps
Encoder–decoder (cross) attention for *"The boys are swimming in the pond."*:

| General | Multiplicative | Additive |
|---|---|---|
| ![](reports/figures/attention_general.png) | ![](reports/figures/attention_multiplicative.png) | ![](reports/figures/attention_additive.png) |

General attention produces a sharp, interpretable alignment: the first generated word ڈق ("boy") attends almost entirely to *boy*. Additive attention is nearly uniform across the source, so it has not learnt a useful alignment. This matches its weaker scores.

---

## 🌐 Web application

**Backend (`app/app.py`, FastAPI)**

| Endpoint | Description |
|---|---|
| `GET /health` | loaded models, device, dataset size |
| `POST /translate` | `{"text": "...", "beam_size": 5}` → translations from General, Multiplicative, Additive and NLLB-200, plus **dictionary matches** (headword, romanisation, POS, gloss) and the **closest example sentence** from the dictionary (TF-IDF) |
| `GET /lookup?q=word` | search the Khowar–English lexicon in either direction |

Example:
```json
POST /translate  {"text": "I have come today."}
{
  "translations": {
    "general": "ہ نونوتام۔", "multiplicative": "مہ ڈیکی۔",
    "additive": "ہیمان۔", "nllb": "ہ نون گیتی ا سوم۔"
  },
  "dictionary": [{"english": "today", "khowar": "اوچوہتی", "romanization": "očóhti", "pos": "adv", ...}],
  "similar_example": {"english": "I have come today.", "khowar": "اوا ہن ون گیتیاسوم۔", "similarity": 1.0}
}
```

**Frontend (`app/frontend`, React + Material UI).** The user types English, presses **Translate**, and the app calls `/translate` with Axios (showing a spinner meanwhile). It then renders three tables: model translations, dictionary matches, and the closest dictionary example, over Chitral landscape backgrounds.

| Second example | Interactive API docs (`/docs`) |
|---|---|
| ![](reports/figures/app/translate_2.jpg) | ![](reports/figures/app/api_docs.png) |

---

## 🚀 How to run

### 1. Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install transformers          # only needed for NLLB fine-tuning / serving
cd app/frontend && npm install && cd ../..
```

### 2. Reproduce the pipeline
Place the dictionary `.docx` in the project root first.
```bash
python pipeline/build_dataset.py
python pipeline/sweep.py
python pipeline/train.py --attention all --layers 3 --heads 4 --dropout 0.1 --lr 3e-4 --patience 15 --vocab_size 1000
python pipeline/finetune_nllb.py          # optional, ~30 min on a 6 GB GPU
python pipeline/evaluate.py               # metrics.json, test_predictions.csv, figures
```
The trained Transformer checkpoints are already in `models/v2/`, so you can skip straight to the app. The fine-tuned NLLB model (1.2 GB) is too large for GitHub, so it is hosted on **[Hugging Face](https://huggingface.co/ToobiBabe/nllb-200-khowar)**. The app downloads it automatically on first start, or uses a local copy in `models/nllb-khowar/` if you ran `finetune_nllb.py`.

Using the model directly:
```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
repo = "ToobiBabe/nllb-200-khowar"
tok = AutoTokenizer.from_pretrained(repo, src_lang="eng_Latn", tgt_lang="urd_Arab")
model = AutoModelForSeq2SeqLM.from_pretrained(repo)
out = model.generate(**tok("I have come today.", return_tensors="pt"),
                     forced_bos_token_id=tok.convert_tokens_to_ids("urd_Arab"), num_beams=4)
# map back the 4 Khowar letters NLLB lacks (see pipeline/finetune_nllb.py)
print(tok.decode(out[0], skip_special_tokens=True).translate(str.maketrans("ڇښږڃ", "ݯݰݱݮ")))
```

### 3. Run the web app
```powershell
.\run_demo.ps1
```
or manually:
```bash
cd app && uvicorn app:app --port 8000          # backend  -> http://127.0.0.1:8000/docs
cd app/frontend && npm start                    # frontend -> http://localhost:3000
```
Set `DISABLE_NLLB=1` to skip loading NLLB (for example on a machine without a GPU or internet access).

### 4. Rebuild the demo video
With both servers running: `python demo/make_video.py` (Windows; needs Playwright + Chrome, pyttsx3, imageio-ffmpeg).

---

## 🗂 v1 (original notebooks)

The first submission (`notebooks/v1/`) used the PDF-extracted data, NLTK/CAMeL Tools word tokenisation, TorchText vocabularies, and 10 epochs of training:

| Attention | Train loss | Train PPL | Valid loss | Valid PPL |
|---|---|---|---|---|
| General | 0.018 | 1.018 | 8.873 | 7,138 |
| Multiplicative | 0.025 | 1.026 | 9.262 | 10,532 |
| Additive | 0.039 | 1.039 | 9.495 | 13,300 |

The near-zero train loss together with a validation PPL in the thousands shows **severe overfitting**. The v2 changes fix this: clean data, a leakage-free split, subword tokenisation, regularisation, early stopping and a tuned config bring valid PPL down from **7,138 to 89**.

<details><summary>v1 figures</summary>

![](reports/figures/v1/train_loss.png)
![](reports/figures/v1/Validation_loss.png)
![](reports/figures/v1/Attention_general.png)
![](reports/figures/v1/Attention_multi.png)
![](reports/figures/v1/attention_additive.png)
</details>

---

## ⚠️ Limitations and future work
- The corpus is tiny (~900 sentence pairs) and comes from a single source, the dictionary, so the domain and register are narrow.
- Khowar spelling is not standardised, so word-level BLEU underestimates quality. A human evaluation by native speakers would be more reliable.
- Next steps: back-translation from monolingual Khowar text, fine-tuning larger NLLB/mBART models with LoRA, and Khowar → English direction.

## 🙏 Acknowledgements
- *A Digital Khowar–English Dictionary with Audio* (first edition), the source of all parallel data.
- Meta AI, [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M).
- Bahdanau et al. (2015) and Luong et al. (2015) for the additive and multiplicative attention formulations.
