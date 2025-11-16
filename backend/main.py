from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv

# Import the *instance* of the chain from our llm_chain module
from llm_chain import llm_chain

# Load environment variables (GROQ_API_KEY)
load_dotenv()

app = FastAPI(
    title="AstroGPT API",
    description="API for generating Vedic Kundli data and getting AI-powered astrological insights."
)

# --- CORS Configuration ---
origins = app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Data Models ---
class BirthData(BaseModel):
    name: str
    gender: str
    year: int
    month: int
    day: int
    hour: int
    min: int
    sec: int = 0
    place: str
    longitude: float
    latitude: float
    timezone: str = Field(..., pattern=r"^[+-]?\d+(\.\d+)?$")

class Query(BaseModel):
    birth_data: BirthData
    question: str

# --- API Endpoints ---

@app.get("/")
def read_root():
    return {"status": "AstroGPT API is running."}


@app.post("/ask-question")
async def ask_question(query: Query):
    """
    Main endpoint. Takes birth data and a question,
    generates Kundli, and returns an AI-powered analysis.
    """
    try:
        # Format the input for our LCEL chain
        input_data = {
            "birth_data": query.birth_data.model_dump(),
            "question": query.question
        }
        
        # Invoke the chain asynchronously
        # The chain will handle data generation, prompting, and AI call
        answer = await llm_chain.ainvoke(input_data)
        
        return {"answer": answer}
    
    except Exception as e:
        # Handle errors from the astrology library or the LLM
        print(f"Error in /ask-question: {e}")
        raise HTTPException(status_code=500, detail=str(e))