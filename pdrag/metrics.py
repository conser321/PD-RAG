"""Open-domain exact match and token F1 with alternative references."""

from collections import Counter
import re
import string


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(prediction, references):
    prediction = normalize(prediction)
    predicted_tokens = prediction.split()
    em = 0
    f1 = 0.0
    for reference in references:
        target = normalize(reference)
        em = max(em, int(prediction == target))
        if {prediction, target} & {"yes", "no", "noanswer"} and prediction != target:
            continue
        target_tokens = target.split()
        if not predicted_tokens or not target_tokens:
            f1 = max(f1, float(predicted_tokens == target_tokens))
            continue
        overlap = sum((Counter(predicted_tokens) & Counter(target_tokens)).values())
        f1 = max(f1, 2 * overlap / (len(predicted_tokens) + len(target_tokens)))
    return em, f1
