import math


class SimilarityCalculator:
    """Calculates similarity metrics across vectors, sets, and rating lists."""

    @staticmethod
    def cosine_similarity(vec1, vec2):
        """Return cosine similarity between two numeric vectors (0.0 to 1.0 for non-negative inputs)."""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0

        similarity = dot_product / (norm1 * norm2)
        return max(-1.0, min(1.0, similarity))

    @staticmethod
    def jaccard_similarity(set1, set2):
        """Return Jaccard similarity between two collections/sets in [0.0, 1.0]."""
        s1 = set(set1) if set1 is not None else set()
        s2 = set(set2) if set2 is not None else set()

        union = s1 | s2
        if not union:
            return 0.0

        return len(s1 & s2) / len(union)

    @staticmethod
    def pearson_correlation(ratings1, ratings2):
        """Return Pearson correlation coefficient between two rating sequences in [-1.0, 1.0]."""
        if not ratings1 or not ratings2 or len(ratings1) != len(ratings2):
            return 0.0

        n = len(ratings1)
        if n < 2:
            return 0.0

        mean1 = sum(ratings1) / n
        mean2 = sum(ratings2) / n

        numerator = sum((x - mean1) * (y - mean2) for x, y in zip(ratings1, ratings2))
        denom1 = math.sqrt(sum((x - mean1) ** 2 for x in ratings1))
        denom2 = math.sqrt(sum((y - mean2) ** 2 for y in ratings2))

        if denom1 == 0.0 or denom2 == 0.0:
            return 0.0

        corr = numerator / (denom1 * denom2)
        return max(-1.0, min(1.0, corr))


if __name__ == "__main__":
    calc = SimilarityCalculator()
    assert round(calc.cosine_similarity([1, 0, 1], [1, 0, 1]), 4) == 1.0
    assert calc.cosine_similarity([0, 0], [1, 2]) == 0.0
    assert round(calc.jaccard_similarity({"ml", "python"}, {"python", "sql"}), 4) == round(1 / 3, 4)
    assert calc.jaccard_similarity(set(), {"a"}) == 0.0
    assert round(calc.pearson_correlation([5, 3, 1], [5, 3, 1]), 4) == 1.0
    print("similarity.py self-tests passed.")
