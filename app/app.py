"""FastAPI backend for the English -> Khowar translator.

Run from the `app/` folder:
    uvicorn app:app --reload --port 8000

Endpoints
    GET  /                 welcome message
    GET  /health           loaded models + dataset size
    POST /translate        {"text": "..."} -> translations from the three attention models
                           (and the fine-tuned NLLB-200 model if present),
                           plus dictionary matches and the most similar corpus example
    GET  /lookup?q=word    search the Khowar-English lexicon (English or Khowar query)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from inference import DATA_DIR, Translator  # noqa: E402
from text_norm import model_input_english, normalize_khowar  # noqa: E402

translator = Translator()
print(f"Loaded models: {list(translator.models)} on {translator.device}")

# Optional transfer-learning model (~1.2 GB, not stored in git). Uses the local copy in
# models/nllb-khowar if present, otherwise downloads it from the Hugging Face Hub.
NLLB_HUB_ID = os.environ.get("NLLB_MODEL", "ToobiBabe/nllb-200-khowar")
nllb = None
if os.environ.get("DISABLE_NLLB") != "1":
    local = ROOT / "models" / "nllb-khowar"
    source = local if (local / "config.json").exists() else NLLB_HUB_ID
    try:
        from finetune_nllb import NLLBTranslator
        nllb = NLLBTranslator(source)
        print(f"Loaded fine-tuned NLLB-200 from {source}")
    except Exception as e:  # missing transformers, no network, etc. – serve the other models
        print(f"NLLB-200 not loaded ({type(e).__name__}: {e})")

LEXICON = pd.read_csv(DATA_DIR / "lexicon.csv").fillna("")
SENTENCES = pd.read_csv(DATA_DIR / "sentences.csv").fillna("")
_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
_X = _vec.fit_transform(SENTENCES["english"].map(model_input_english))
_STOP = {"a", "an", "the", "is", "are", "am", "was", "were", "be", "to", "of", "in", "on", "at",
         "and", "or", "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her",
         "this", "that", "for", "with", "s", "t", "do", "does", "did", "not", "has", "have"}

app = FastAPI(title="Khowar Translation API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    beam_size: int = Field(5, ge=1, le=10)


def lexicon_matches(text: str, limit: int = 6):
    words = [w for w in re.findall(r"[a-z']+", model_input_english(text)) if w not in _STOP]
    out, seen = [], set()
    for w in words:
        pat = re.compile(rf"(^|[\s,;|(])(to )?{re.escape(w)}(s|es|ed|ing)?($|[\s,;|)])")
        hits = LEXICON[LEXICON["senses"].str.lower().str.contains(pat)]
        for r in hits.head(2).itertuples():
            if r.entry_id in seen:
                continue
            seen.add(r.entry_id)
            out.append({"english": w, "khowar": r.headword, "romanization": r.romanization,
                        "pos": r.pos, "gloss": r.gloss})
    return out[:limit]


def similar_example(text: str):
    sims = linear_kernel(_vec.transform([model_input_english(text)]), _X)[0]
    i = int(sims.argmax())
    r = SENTENCES.iloc[i]
    return {"english": r["english_raw"], "khowar": r["khowar"], "similarity": round(float(sims[i]), 3)}


@app.get("/")
def home():
    return {"message": "Welcome to the Khowar Translation API! Use /docs to test."}


@app.get("/health")
def health():
    return {"status": "ok", "models": list(translator.models) + (["nllb"] if nllb else []), "device": str(translator.device),
            "lexicon_entries": len(LEXICON), "example_sentences": len(SENTENCES)}


@app.post("/translate")
def get_translation(request: TranslationRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text is empty.")
    translations = {name: translator.translate(text, name, beam_size=request.beam_size)
                    for name in translator.models}
    if nllb is not None:
        translations["nllb"] = nllb.translate(text, beam_size=min(request.beam_size, 4))
    return {
        "input": text,
        "translations": translations,
        "dictionary": lexicon_matches(text),
        "similar_example": similar_example(text),
    }


@app.get("/lookup")
def lookup(q: str, limit: int = 10):
    q = q.strip()
    if not q:
        return {"query": q, "results": []}
    if re.search("[\\u0600-\\u06FF\\u0750-\\u077F]", q):
        hits = LEXICON[LEXICON["headword"].str.contains(re.escape(normalize_khowar(q)))]
    else:
        hits = LEXICON[LEXICON["senses"].str.contains(re.escape(q), case=False)
                       | LEXICON["romanization"].str.contains(re.escape(q), case=False)]
    cols = ["headword", "romanization", "pos", "gloss"]
    return {"query": q, "results": hits[cols].head(limit).to_dict(orient="records")}
