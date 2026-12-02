from similarity import SimilarityCalculator


class CandidateGenerator:
    """Generates candidate item IDs via collaborative, content-based, popular, or hybrid strategies."""

    def __init__(self, user_history, item_features, item_popularity):
        """
        user_history: dict[user_id, list[item_id]]
        item_features: dict[item_id, set[str] | list[str]]
        item_popularity: dict[item_id, float | int]
        """
        self.user_history = user_history or {}
        self.item_features = {
            item_id: set(tags) for item_id, tags in (item_features or {}).items()
        }
        self.item_popularity = item_popularity or {}
        self.similarity = SimilarityCalculator()

    def popularity_candidates(self, limit=30):
        """Return top popular item IDs overall."""
        if limit <= 0 or not self.item_popularity:
            return []

        ranked = sorted(
            self.item_popularity.items(),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [item_id for item_id, _ in ranked[:limit]]

    def collaborative_candidates(self, user_id, limit=30):
        """Return items liked by users with overlapping history, excluding already-seen items."""
        if limit <= 0:
            return []

        target_items = set(self.user_history.get(user_id, []))
        if not target_items:
            return self.popularity_candidates(limit)

        scores = {}
        for other_user, other_items in self.user_history.items():
            if other_user == user_id:
                continue
            other_set = set(other_items)
            sim = self.similarity.jaccard_similarity(target_items, other_set)
            if sim <= 0.0:
                continue
            for item_id in other_set - target_items:
                scores[item_id] = scores.get(item_id, 0.0) + sim

        if not scores:
            return self.popularity_candidates(limit)

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return [item_id for item_id, _ in ranked[:limit]]

    def content_based_candidates(self, user_id, limit=30):
        """Return items whose feature tags resemble items in the user's history."""
        if limit <= 0:
            return []

        history = self.user_history.get(user_id, [])
        seen = set(history)
        if not history or not self.item_features:
            return self.popularity_candidates(limit)

        user_tags = set()
        for item_id in history:
            user_tags |= self.item_features.get(item_id, set())

        if not user_tags:
            return self.popularity_candidates(limit)

        scores = {}
        for item_id, tags in self.item_features.items():
            if item_id in seen:
                continue
            sim = self.similarity.jaccard_similarity(user_tags, tags)
            if sim > 0.0:
                scores[item_id] = sim

        if not scores:
            return self.popularity_candidates(limit)

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return [item_id for item_id, _ in ranked[:limit]]

    def hybrid_candidates(self, user_id, limit=30):
        """Combine collaborative, content-based, and popularity candidates without duplicates."""
        if limit <= 0:
            return []

        seen = set(self.user_history.get(user_id, []))
        combined = []
        added = set()

        sources = [
            self.collaborative_candidates(user_id, limit=limit),
            self.content_based_candidates(user_id, limit=limit),
            self.popularity_candidates(limit=limit),
        ]

        for source_list in sources:
            for item_id in source_list:
                if item_id not in seen and item_id not in added:
                    added.add(item_id)
                    combined.append(item_id)
                    if len(combined) >= limit:
                        return combined

        return combined


if __name__ == "__main__":
    gen = CandidateGenerator(
        user_history={"u1": ["i1", "i2"], "u2": ["i1", "i3"], "u_cold": []},
        item_features={
            "i1": {"python", "ai"},
            "i2": {"python", "data"},
            "i3": {"python", "ml"},
            "i4": {"sql", "bi"},
        },
        item_popularity={"i3": 90, "i1": 80, "i4": 60, "i2": 50},
    )
    assert len(gen.hybrid_candidates("u1", limit=2)) == 2
    assert gen.hybrid_candidates("u_cold", limit=2) == ["i3", "i1"]
    print("candidate_gen.py self-tests passed.")
