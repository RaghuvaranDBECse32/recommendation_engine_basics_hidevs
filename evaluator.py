import math


class RecommendationEvaluator:
    """Evaluates recommendation quality using Precision@k, Recall@k, and NDCG@k."""

    @staticmethod
    def precision_at_k(recommendations, relevant_items, k):
        """Fraction of top-k recommended items that are relevant."""
        if k <= 0 or not recommendations:
            return 0.0
        relevant_set = set(relevant_items or [])
        top_k = recommendations[:k]
        hits = sum(1 for item in top_k if item in relevant_set)
        return hits / k

    @staticmethod
    def recall_at_k(recommendations, relevant_items, k):
        """Fraction of all relevant items that appear in the top-k recommendations."""
        relevant_set = set(relevant_items or [])
        if k <= 0 or not relevant_set or not recommendations:
            return 0.0
        top_k = recommendations[:k]
        hits = sum(1 for item in top_k if item in relevant_set)
        return hits / len(relevant_set)

    @staticmethod
    def ndcg_at_k(recommendations, relevant_items, k):
        """Normalized Discounted Cumulative Gain at k with binary relevance."""
        relevant_set = set(relevant_items or [])
        if k <= 0 or not relevant_set or not recommendations:
            return 0.0

        top_k = recommendations[:k]
        dcg = 0.0
        for idx, item in enumerate(top_k):
            if item in relevant_set:
                dcg += 1.0 / math.log2(idx + 2)

        ideal_hits = min(len(relevant_set), k)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
        if idcg == 0.0:
            return 0.0

        return dcg / idcg

    def evaluate_all(self, recommendations_dict, ground_truth_dict, k=5):
        """Compute average Precision@k, Recall@k, and NDCG@k across users with ground truth."""
        if not recommendations_dict or not ground_truth_dict or k <= 0:
            return {
                f"precision@{k}": 0.0,
                f"recall@{k}": 0.0,
                f"ndcg@{k}": 0.0,
            }

        precisions = []
        recalls = []
        ndcgs = []

        for user_id, relevant in ground_truth_dict.items():
            if not relevant or user_id not in recommendations_dict:
                continue
            recs = recommendations_dict[user_id]
            precisions.append(self.precision_at_k(recs, relevant, k))
            recalls.append(self.recall_at_k(recs, relevant, k))
            ndcgs.append(self.ndcg_at_k(recs, relevant, k))

        if not precisions:
            return {
                f"precision@{k}": 0.0,
                f"recall@{k}": 0.0,
                f"ndcg@{k}": 0.0,
            }

        return {
            f"precision@{k}": sum(precisions) / len(precisions),
            f"recall@{k}": sum(recalls) / len(recalls),
            f"ndcg@{k}": sum(ndcgs) / len(ndcgs),
        }


if __name__ == "__main__":
    ev = RecommendationEvaluator()
    metrics = ev.evaluate_all({"u1": ["i1", "i2", "i3"]}, {"u1": ["i1", "i3"]}, k=3)
    assert round(metrics["precision@3"], 4) == round(2 / 3, 4)
    assert metrics["recall@3"] == 1.0
    print("evaluator.py self-tests passed.")
