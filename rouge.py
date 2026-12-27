from typing import Dict, List

from rouge_score import rouge_scorer


ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]


def rouge_scores(predictions: List[str], references: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
    totals = {rouge_type: 0.0 for rouge_type in ROUGE_TYPES}

    for prediction, reference in zip(predictions, references):
        scores = scorer.score(reference, prediction)
        for rouge_type in ROUGE_TYPES:
            totals[rouge_type] += scores[rouge_type].fmeasure

    count = max(len(predictions), 1)
    return {rouge_type: round(100 * total / count, 2) for rouge_type, total in totals.items()}


def lead_baseline(texts: List[str], n_words: int = 10) -> List[str]:
    return [" ".join(text.split()[:n_words]) for text in texts]
