import train


def load_model():
    if (
        not train.MODEL_JSON_PATH.exists()
        or train.MODEL_JSON_PATH.stat().st_size == 0
    ):
        return None
    return train.email_app


def predict_email(email):
    if (
        not train.MODEL_JSON_PATH.exists()
        or train.MODEL_JSON_PATH.stat().st_size == 0
    ):
        return {"error": "No model found. Please train first at /train"}

    result = train.email_app(email=email)
    return {
        "email": email,
        "status": result.status,
        "reasoning": result.reasoning,
    }
