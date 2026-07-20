from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from deep_translator import GoogleTranslator

app = FastAPI(title="Professional Translation Engine")

# Permit the local UI file to query the backend endpoints securely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TranslationRequest(BaseModel):
    text: str
    source_lang: str
    target_lang: str

@app.post("/translate")
async def translate_text(payload: TranslationRequest):
    if not payload.text.strip():
        return {"translated_text": ""}
    
    try:
        # 'auto' lets the backend identify the source language dynamically
        translated = GoogleTranslator(
            source=payload.source_lang, 
            target=payload.target_lang
        ).translate(payload.text)
        return {"translated_text": translated}
    except Exception as e:
        return {"error": str(e)}