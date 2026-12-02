import streamlit as st

from candidate_gen import CandidateGenerator
from evaluator import RecommendationEvaluator
from scorer import RecommendationScorer
from similarity import SimilarityCalculator

st.set_page_config(page_title="Recommendation Engine Demo", layout="centered")
st.title("Recommendation Engine Core Components")

user_history = {
    "u1": ["item_1", "item_2"],
    "u2": ["item_1", "item_3"],
    "u3": ["item_4"],
    "cold_user": [],
}
item_features = {
    "item_1": {"python", "ml"},
    "item_2": {"python", "data"},
    "item_3": {"ml", "deep_learning"},
    "item_4": {"sql", "analytics"},
    "item_5": {"python", "ml", "nlp"},
}
item_popularity = {
    "item_3": 95,
    "item_5": 88,
    "item_2": 75,
    "item_4": 60,
    "item_1": 50,
}

selected_user = st.selectbox("Select User", list(user_history.keys()))
top_k = st.slider("Top-K Recommendations", min_value=1, max_value=5, value=3)

gen = CandidateGenerator(user_history, item_features, item_popularity)
candidates = gen.hybrid_candidates(selected_user, limit=10)

scorer = RecommendationScorer()
scorer.add_scorer("relevance", lambda u, item, ctx: ctx.get("relevance", {}).get(item, 0.5), 0.5)
scorer.add_scorer("recency", lambda u, item, ctx: ctx.get("recency", {}).get(item, 0.5), 0.3)
scorer.add_scorer("popularity", lambda u, item, ctx: ctx.get("popularity", {}).get(item, 0.5), 0.2)

context = {
    "relevance": {"item_3": 0.95, "item_5": 0.90, "item_4": 0.30, "item_2": 0.70, "item_1": 0.65},
    "recency": {"item_3": 0.80, "item_5": 0.95, "item_4": 0.40, "item_2": 0.60, "item_1": 0.50},
    "popularity": {"item_3": 0.95, "item_5": 0.88, "item_4": 0.60, "item_2": 0.75, "item_1": 0.50},
}

ranked = scorer.rank_candidates(selected_user, candidates, limit=top_k, context=context)

st.subheader("Ranked Recommendations")
for entry in ranked:
    st.write(f"- **{entry['item_id']}** — {entry['explanation']}")

calc = SimilarityCalculator()
st.caption(
    f"Sample Cosine([1,0,1], [1,0,0]): {calc.cosine_similarity([1, 0, 1], [1, 0, 0]):.2f} | "
    f"Sample Jaccard({{'ml','python'}}, {{'python','sql'}}): {calc.jaccard_similarity({'ml','python'}, {'python','sql'}):.2f}"
)

evaluator = RecommendationEvaluator()
recs_map = {selected_user: [r["item_id"] for r in ranked]}
truth_map = {selected_user: ["item_3", "item_5"]}
metrics = evaluator.evaluate_all(recs_map, truth_map, k=top_k)
st.subheader("Evaluation Metrics")
st.json(metrics)
