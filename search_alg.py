import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ─── 1. COSINE SIMILARITY SEARCH ───────────────────────────────────────────
def cosine_search(query_vec, document_vecs):
    """Find the most similar document to the query using cosine similarity."""
    query_vec = np.array(query_vec).reshape(1, -1)
    document_vecs = np.array(document_vecs)
    scores = cosine_similarity(query_vec, document_vecs)[0]
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return ranked  # list of (index, score)


# ─── 2. LINEAR / SEQUENTIAL SEARCH ────────────────────────────────────────
def linear_search(arr, target):
    """Search for target in list, return index or -1."""
    for i, val in enumerate(arr):
        if val == target:
            return i
    return -1


# ─── 3. BINARY SEARCH ──────────────────────────────────────────────────────
def binary_search(arr, target):
    """Search in a SORTED list. Returns index or -1."""
    low, high = 0, len(arr) - 1
    while low <= high:
        mid = (low + high) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1


# ─── 4. JUMP SEARCH ────────────────────────────────────────────────────────
def jump_search(arr, target):
    """Jump search on a sorted list."""
    n = len(arr)
    step = int(n ** 0.5)
    prev = 0
    while arr[min(step, n) - 1] < target:
        prev = step
        step += int(n ** 0.5)
        if prev >= n:
            return -1
    for i in range(prev, min(step, n)):
        if arr[i] == target:
            return i
    return -1


# ─── 5. INTERPOLATION SEARCH ───────────────────────────────────────────────
def interpolation_search(arr, target):
    """Works best on uniformly distributed sorted arrays."""
    low, high = 0, len(arr) - 1
    while low <= high and arr[low] <= target <= arr[high]:
        pos = low + ((target - arr[low]) * (high - low) // (arr[high] - arr[low]))
        if arr[pos] == target:
            return pos
        elif arr[pos] < target:
            low = pos + 1
        else:
            high = pos - 1
    return -1


# ─── DEMO ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Cosine Search
    docs = [[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    query = [1, 1, 0]
    print("Cosine Search Results:", cosine_search(query, docs))

    # Linear Search
    data = [5, 3, 8, 1, 9, 2]
    print("Linear Search (8):", linear_search(data, 8))

    # Binary Search
    sorted_data = [1, 2, 3, 5, 8, 9]
    print("Binary Search (5):", binary_search(sorted_data, 5))

    # Jump Search
    print("Jump Search (8):", jump_search(sorted_data, 8))

    # Interpolation Search
    print("Interpolation Search (3):", interpolation_search(sorted_data, 3))