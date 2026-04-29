import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import dspy
from dspy.teleprompt import GEPA

MODEL_JSON_PATH = Path(__file__).resolve().parent / "optimized_program.json"

# Setup model
lm = dspy.LM(
    os.getenv("OPENROUTER_BASE_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    api_base=os.getenv("OPENROUTER_BASE_URL"),
    cache=False,
)
dspy.configure(lm=lm)


class EmailClassification(dspy.Signature):
    """Decide if the email indicates an actionable task (yes) or not (no)."""

    email = dspy.InputField()
    status = dspy.OutputField(desc="Exactly 'yes' or 'no'.")


class EmailClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(EmailClassification)

    def forward(self, email):
        return self.classify(email=email)


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    gold_s = (getattr(gold, "status", None) or "").strip().lower()
    pred_s = (getattr(pred, "status", None) or "").strip().lower()
    return 1.0 if gold_s == pred_s else 0.0


email_app = EmailClassifier()
if MODEL_JSON_PATH.exists() and MODEL_JSON_PATH.stat().st_size > 0:
    email_app.load(str(MODEL_JSON_PATH))


def train_model(training_data):
    examples = []
    for item in training_data:
        ex = dspy.Example(email=item["email"], status=item["status"]).with_inputs(
            "email"
        )
        examples.append(ex)

    reflection_model = (
        os.getenv("OPENROUTER_REFLECTION_MODEL") or ""
    ).strip() or os.getenv("OPENROUTER_BASE_MODEL")
    reflection_lm = dspy.LM(
        reflection_model,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        api_base=os.getenv("OPENROUTER_BASE_URL"),
        cache=False,
        temperature=1.0,
        max_tokens=8192,
    )

    global email_app
    optimizer = GEPA(
        metric=metric,
        auto="light",
        reflection_lm=reflection_lm,
    )
    email_app = optimizer.compile(EmailClassifier(), trainset=examples)
    email_app.save(str(MODEL_JSON_PATH))

    correct = sum(
        1
        for ex in examples
        if email_app(email=ex.email).status.strip().lower()
        == ex.status.strip().lower()
    )
    accuracy = correct / len(examples)

    return accuracy
