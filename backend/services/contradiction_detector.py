from functools import lru_cache

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"


@lru_cache(maxsize=1)
def load_nli_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    return tokenizer, model


class ContradictionDetector:

    def analyze(self, statement_a, statement_b):

        if not statement_a.strip() or not statement_b.strip():
            raise ValueError("Both statements are required.")

        tokenizer, model = load_nli_model()

        inputs = tokenizer(
            statement_a,
            statement_b,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.inference_mode():

            logits = model(**inputs).logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            )[0]

        labels = {
            0: "contradiction",
            1: "entailment",
            2: "neutral"
        }

        scores = {
            labels[index]: round(float(score), 4)
            for index, score in enumerate(probabilities)
        }

        prediction = max(scores, key=scores.get)

        return {
            "statement_a": statement_a,
            "statement_b": statement_b,
            "relationship": prediction,
            "model_score": scores[prediction],
            "scores": scores
        }
