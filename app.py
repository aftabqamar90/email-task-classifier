from fastapi import FastAPI, HTTPException
from scalar_fastapi import get_scalar_api_reference
from pydantic import BaseModel
from typing import List
import train
import predict

app = FastAPI(
    docs_url=None,
    redoc_url=None,
)


@app.get("/docs", include_in_schema=False)
def scalar_docs():
    return get_scalar_api_reference(
        openapi_url=app.openapi_url,
        title="Email Task Classifier API",
    )

# Request/Response models
class TrainData(BaseModel):
    training_data: List[dict]  # [{"email": "...", "status": "yes/no"}]

class EmailRequest(BaseModel):
    email: str

class EmailResponse(BaseModel):
    email: str
    status: str
    reasoning: str

# ========== ENDPOINT 1: TRAIN ==========
@app.post("/train")
def train_model(data: TrainData):
    try:
        accuracy = train.train_model(data.training_data)
        return {
            "message": "Model trained successfully!",
            "accuracy": accuracy,
            "examples_used": len(data.training_data)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ========== ENDPOINT 2: PREDICT ==========
@app.post("/predict", response_model=EmailResponse)
def predict_email(request: EmailRequest):
    result = predict.predict_email(request.email)
    
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    
    return EmailResponse(
        email=result["email"],
        status=result["status"],
        reasoning=result["reasoning"]
    )

# ========== HEALTH CHECK ==========
@app.get("/")
def health():
    return {"status": "API is running", "model_loaded": predict.load_model() is not None}

# Run the app
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)