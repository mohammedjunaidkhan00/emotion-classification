from   tensorflow.keras.preprocessing.sequence import pad_sequences
from fastapi import FastAPI, staticfiles, HTTPException
from pydantic import BaseModel, Field, field_validator
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from keras.models import load_model
import numpy as np
import pickle
import re



# 1. Model Path
model_path      = "Artifacts/BiGRU_Model.keras"
tokenizer_path  = "Artifacts/tokenizer.pkl"
maxlen          = 66 
label_name      = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
index_to_emoji  = {
    0: "😢",  # sadness
    1: "😄",  # joy
    2: "❤️",  # love
    3: "😡",  # anger
    4: "😨",  # fear
    5: "😲"   # surprise
}


# Preprocess the input text
def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"'", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Request and Response Schemas
class TextInput(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Input text or sentence to analyze for emotion classification.",
        json_schema_extra={"example": "OMG I finally cleared my final exams and got the job offer!!"}
        )

    # Reject strings that only contain spaces/newlines
    @field_validator("text")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text cannot be empty or contain only whitespace.")
        return value


class PredictionResponse(BaseModel):
    text:               str
    predicted_emotion:  str
    confidence:         float
    all_probability:    dict[str, float]


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool




dl_model = {}
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading the model and tokenizer...")
    dl_model["BiGRU"] = load_model(model_path)
    with open(tokenizer_path, "rb") as file:
        dl_model["Tokenizer"] = pickle.load(file)
    print("model and tokenizer load successfuly...")

    yield

    dl_model.clear()



app = FastAPI(lifespan=lifespan)

# 1. CORS Middleware (Allows React, HTML/JS, or Streamlit frontends to call your API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production, replace "*" with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount('/static', staticfiles.StaticFiles(directory="static"), name="static")




@app.get("/", include_in_schema=False)
def server_ui():
    return FileResponse('static/index.html')


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="Server is running", model_loaded=bool(dl_model))


@app.post("/predict", response_model=PredictionResponse)
def predict_emotion(input_text: TextInput):

    BiGRU     = dl_model.get("BiGRU")
    tokenizer = dl_model.get("Tokenizer")
    if BiGRU is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model or Tokenizer is not loaded yet. Please try again later."
        )

    # preprocess text
    clean_text = preprocess_text(text=input_text.text)

    # convert word into token
    tokenize_text = tokenizer.texts_to_sequences([clean_text])
    sample_pad_seq = pad_sequences(tokenize_text, maxlen=maxlen, padding="post", truncating="post")

    # probability
    probabilitys = BiGRU.predict(sample_pad_seq, verbose=0)[0].tolist()

    top_emotion_index = int(np.argmax(probabilitys))
    predicted_emotion = label_name[top_emotion_index]
    confidence = round(probabilitys[top_emotion_index] * 100, 2)

    all_probability = {
        label: round(prob * 100, 5)
        for label, prob in zip(label_name, probabilitys)
        }

    return PredictionResponse(
        text=input_text.text,
        predicted_emotion=f"{predicted_emotion} {index_to_emoji[top_emotion_index]}",
        confidence=confidence,
        all_probability=all_probability
    )






    