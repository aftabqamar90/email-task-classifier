# Email Task Classifier API

This project provides a FastAPI service that classifies whether an email contains an actionable task.

## Purpose

- Detect if an email should be marked as a task (`yes`) or not (`no`).
- Train and optimize a DSPy-based classifier from labeled examples.
- Expose simple API endpoints for training and prediction.

## Tech Stack

- FastAPI for the API server
- DSPy (`dspy-ai`) for model program and optimization
- GEPA teleprompter for training/optimization
- Scalar docs UI for API documentation

## Required Environment Variables

Create a `.env` file with:

- `OPENROUTER_BASE_MODEL`: Base model name used for classification.
- `OPENROUTER_API_KEY`: API key for model provider access.
- `OPENROUTER_BASE_URL`: Base URL for OpenRouter-compatible API.
- `OPENROUTER_REFLECTION_MODEL` (optional): Model used during GEPA reflection; falls back to `OPENROUTER_BASE_MODEL` if not set.

## Install and Run

```bash
pip install -r requirements.txt
python app.py
```

API runs on:

- `http://0.0.0.0:8000`

Docs (Scalar UI):

- `http://localhost:8000/docs`

## Model File

- Trained program is saved to `optimized_program.json`.
- If this file is missing or empty, prediction returns an error asking to train first.

## API Endpoints

### `GET /`

Health check endpoint.

Response example:

```json
{
  "status": "API is running",
  "model_loaded": true
}
```

### `POST /train`

Train/optimize the classifier using labeled samples.

Request body parameters:

- `training_data` (array, required): List of training objects.
  - `email` (string, required): Email text content.
  - `status` (string, required): Label, expected values are `yes` or `no`.

Request example:

```json
{
  "training_data": [
    { "email": "Please send the invoice by Friday.", "status": "yes" },
    { "email": "Thanks for the update, have a great day!", "status": "no" }
  ]
}
```

Success response example:

```json
{
  "message": "Model trained successfully!",
  "accuracy": 1.0,
  "examples_used": 2
}
```

### `POST /predict`

Predict whether a single email is actionable.

Request body parameters:

- `email` (string, required): Email text to classify.

Request example:

```json
{
  "email": "Can you prepare the Q2 report by tomorrow?"
}
```

Success response example:

```json
{
  "email": "Can you prepare the Q2 report by tomorrow?",
  "status": "yes",
  "reasoning": "The email asks for a concrete deliverable by a deadline."
}
```

Error behavior:

- Returns `404` from `/predict` if no trained model exists yet.

