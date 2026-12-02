# Recommendation Engine Core Components

A modular Python implementation of the core algorithmic components of a recommendation engine—similarity calculation, candidate generation, weighted scoring/ranking, and offline evaluation—paired with an interactive Streamlit demo app.

## Project Structure

- `similarity.py` — `SimilarityCalculator` implementing cosine similarity, Jaccard similarity, and Pearson correlation with zero-norm, empty-set, and constant-input safeguards.
- `candidate_gen.py` — `CandidateGenerator` implementing collaborative, content-based, popularity, and hybrid candidate generation with cold-start fallback.
- `scorer.py` — `RecommendationScorer` supporting weighted scoring functions, `[0, 1]` score normalization, ranking, and human-readable explanations.
- `evaluator.py` — `RecommendationEvaluator` computing `Precision@k`, `Recall@k`, and `NDCG@k`, plus `evaluate_all` across users.
- `test.py` — Test suite verifying similarity edge cases and end-to-end recommendation pipeline behavior.
- `app.py` — Interactive Streamlit application demonstrating user selection, Top-K tuning, ranked recommendations, similarity metrics, and evaluation scores.
- `requirements.txt` — Python dependencies for running the Streamlit app (`streamlit`).

## How to Run

### Run Automated Tests
```bash
python test.py
