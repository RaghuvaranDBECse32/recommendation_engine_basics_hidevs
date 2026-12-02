class RecommendationScorer:
    """Scores candidate items using registered weighted factor functions and ranks top results."""

    def __init__(self):
        # name -> {"fn": callable(user_id, item_id, context) -> float in [0, 1], "weight": float}
        self.scorers = {}

    def add_scorer(self, name, function, weight=1.0):
        """Register a named scoring function with a non-negative weight."""
        if weight < 0:
            raise ValueError("Scorer weight must be non-negative.")
        self.scorers[name] = {
            "fn": function,
            "weight": float(weight),
        }

    def calculate_score(self, user_id, item_id, context=None):
        """Compute weighted score in [0.0, 1.0] and an explanation string."""
        ctx = context or {}
        if not self.scorers:
            return {"score": 0.0, "explanation": "No scorers registered."}

        total_weight = sum(entry["weight"] for entry in self.scorers.values())
        if total_weight <= 0.0:
            return {"score": 0.0, "explanation": "Total scorer weight is zero."}

        weighted_sum = 0.0
        parts = []

        for name, entry in self.scorers.items():
            raw_val = entry["fn"](user_id, item_id, ctx)
            clamped = max(0.0, min(1.0, float(raw_val)))
            weighted_sum += clamped * entry["weight"]
            parts.append(f"{name}={clamped:.2f} (w={entry['weight']:.2f})")

        final_score = max(0.0, min(1.0, weighted_sum / total_weight))
        explanation = f"Score {final_score:.2f} from " + ", ".join(parts)
        return {
            "item_id": item_id,
            "score": final_score,
            "explanation": explanation,
        }

    def rank_candidates(self, user_id, candidates, limit=10, context=None):
        """Score candidates and return top `limit` entries sorted descending by score."""
        if limit <= 0 or not candidates:
            return []

        unique_candidates = list(dict.fromkeys(candidates))
        scored = [
            self.calculate_score(user_id, item_id, context=context)
            for item_id in unique_candidates
        ]
        scored.sort(key=lambda entry: entry["score"], reverse=True)
        return scored[:limit]


if __name__ == "__main__":
    scorer = RecommendationScorer()
    scorer.add_scorer("relevance", lambda u, i, ctx: ctx.get("relevance", {}).get(i, 0.5), 0.5)
    scorer.add_scorer("recency", lambda u, i, ctx: ctx.get("recency", {}).get(i, 0.5), 0.25)
    scorer.add_scorer("popularity", lambda u, i, ctx: ctx.get("popularity", {}).get(i, 0.5), 0.25)

    ranked = scorer.rank_candidates(
        "u1",
        ["a", "b"],
        limit=2,
        context={
            "relevance": {"a": 0.9, "b": 0.4},
            "recency": {"a": 0.8, "b": 0.6},
            "popularity": {"a": 0.7, "b": 0.5},
        },
    )
    assert ranked[0]["item_id"] == "a"
    assert 0.0 <= ranked[0]["score"] <= 1.0
    print("scorer.py self-tests passed.")
