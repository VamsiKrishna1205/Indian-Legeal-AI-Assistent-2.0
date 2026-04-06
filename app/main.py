from fastapi import FastAPI
from pydantic import BaseModel

from app.rag_pipeline import initialize_rag, ask_question

app = FastAPI(title="AI Legal Assistant API")

# Request model
class QueryRequest(BaseModel):
    query: str


@app.on_event("startup")
def startup_event():
    initialize_rag()


@app.get("/")
def home():
    return {"message": "Legal AI Assistant Running 🚀"}


@app.post("/ask")
def ask(req: QueryRequest):
    try:
        result = ask_question(req.query)
        return result
    except Exception as e:
        return {"error": str(e)}