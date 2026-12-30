import numpy as np
import pytest
from vectorforge.metrics import dot_product, euclidean_distance, cosine_similarity
from vectorforge.flat_index import FlatIndex

# --- 1. Math & Edge-Case Metric Tests ---
def test_metrics_standard_and_opposite():
    # Create two perpendicular vectors (3,0) and (0,4) -> 3-4-5 right triangle
    a = np.array([3.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 4.0], dtype=np.float32)
    neg_a = np.array([-3.0, 0.0], dtype=np.float32)  # Exact opposite direction to 'a'

    # pytest.approx handles tiny floating-point rounding differences
    assert dot_product(a, b) == pytest.approx(0.0)         # Perpendicular dot product = 0
    assert euclidean_distance(a, b) == pytest.approx(5.0)  # Hypotenuse of 3-4-5 = 5.0
    assert cosine_similarity(a, a) == pytest.approx(1.0)   # Same vector = angle 0 deg -> 1.0
    assert cosine_similarity(a, b) == pytest.approx(0.0)   # 90 deg angle -> 0.0
    assert cosine_similarity(a, neg_a) == pytest.approx(-1.0)  # 180 deg opposite -> -1.0

def test_metrics_zero_vectors():
    # Edge case: all-zero vector should safely return 0.0 instead of crashing on division by zero
    zero = np.zeros(4, dtype=np.float32)
    v = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert cosine_similarity(zero, v) == 0.0
    assert cosine_similarity(zero, zero) == 0.0
    assert dot_product(zero, v) == 0.0
    assert euclidean_distance(zero, zero) == 0.0

def test_cosine_scale_invariance_vs_dot():
    # Cosine ignores vector length (both give 1.0), while Dot Product scales with length (100.0)
    unit = np.array([1.0, 0.0], dtype=np.float32)
    scaled = np.array([100.0, 0.0], dtype=np.float32)
    assert cosine_similarity(unit, scaled) == pytest.approx(1.0)
    assert dot_product(unit, scaled) == pytest.approx(100.0)

# --- 2. Boundary & Empty Index Tests ---
def test_empty_index_and_large_k():
    # Searching an empty database should cleanly return an empty list []
    db = FlatIndex(dim=3, metric="cosine")
    assert db.search([1, 0, 0], k=5) == []

    # If k (10) is larger than total stored vectors (2), return all 2 without crashing
    db.bulk_insert([[1, 0, 0], [0, 1, 0]], ["v1", "v2"])
    results = db.search([1, 0, 0], k=10)
    assert len(results) == 2
    assert results[0][0] == "v1"

# --- 3. Metric Ranking Tests ---
def test_euclidean_ascending_vs_cosine_descending():
    vecs = [[1.0, 0.0], [2.0, 0.0], [0.0, 5.0]]
    ids = ["exact", "scaled_same_dir", "far_orthogonal"]

    # Euclidean sorts smallest distance first (0.0 is closest)
    euc_db = FlatIndex(dim=2, metric="euclidean")
    euc_db.bulk_insert(vecs, ids)
    euc_res = euc_db.search([1.0, 0.0], k=3)
    assert [r[0] for r in euc_res] == ["exact", "scaled_same_dir", "far_orthogonal"]
    assert euc_res[0][1] == pytest.approx(0.0)

    # Cosine sorts largest similarity first (1.0 is closest)
    cos_db = FlatIndex(dim=2, metric="cosine")
    cos_db.bulk_insert(vecs, ids)
    cos_res = cos_db.search([1.0, 0.0], k=2)
    assert cos_res[0][1] == pytest.approx(1.0)
    assert cos_res[1][1] == pytest.approx(1.0)

# --- 4. High-Dimensional Stress Test (128D, 1000 vectors) ---
def test_high_dimensional_retrieval():
    # Generate 1,000 random 128-dimensional vectors and verify exact match retrieval
    rng = np.random.default_rng(42)
    vectors = rng.random((1000, 128), dtype=np.float32)
    ids = [f"doc_{i}" for i in range(1000)]

    db = FlatIndex(dim=128, metric="euclidean")
    db.bulk_insert(vectors, ids)

    # Search for vector #567 -> it must be returned at rank #1 with distance ~0.0
    target_idx = 567
    results = db.search(vectors[target_idx], k=1)
    assert results[0][0] == "doc_567"
    assert results[0][1] == pytest.approx(0.0, abs=1e-5)

# --- 5. Error & Ambiguous Input Validation ---
def test_validation_errors():
    # pytest.raises(ValueError) passes ONLY if the code inside throws a ValueError
    with pytest.raises(ValueError):
        FlatIndex(dim=3, metric="manhattan")  # Unsupported metric name

    db = FlatIndex(dim=2, metric="cosine")
    db.insert([1.0, 2.0], "v1")

    with pytest.raises(ValueError):
        db.insert([1.0, 2.0, 3.0], "v2")     # Wrong vector dimension (3 != 2)
    with pytest.raises(ValueError):
        db.insert([3.0, 4.0], "v1")          # Duplicate vector ID
    with pytest.raises(ValueError):
        db.bulk_insert([[1, 2], [3, 4]], ["only_one_id"])  # Mismatched batch lengths
    with pytest.raises(ValueError):
        db.search([1.0], k=1)                # Wrong query dimension (1 != 2)
    with pytest.raises(ValueError):
        db.search([1.0, 2.0], k=0)           # Non-positive k
