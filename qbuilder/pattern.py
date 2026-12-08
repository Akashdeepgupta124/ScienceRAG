"""The current CBSE Class 10 Science paper: 39 questions, 80 marks."""

# (first question, last question, type, marks each), in paper order
CURRENT = [(1, 16, "mcq", 1), (17, 20, "assertion_reason", 1), (21, 26, "very_short", 2),
           (27, 33, "short", 3), (34, 36, "long", 5), (37, 39, "case", 4)]


def scale(total):
    """Shrink the paper to `total` questions, keeping its mix (largest-remainder method).

    Returns (type, marks) for each question, in paper order.
    """
    full = CURRENT[-1][1]
    shares = [(last - first + 1) * total / full for first, last, _, _ in CURRENT]
    counts = [int(share) for share in shares]
    by_remainder = sorted(range(len(shares)), key=lambda i: counts[i] - shares[i])
    for i in by_remainder[:total - sum(counts)]:
        counts[i] += 1
    return [(kind, marks) for (_, _, kind, marks), count in zip(CURRENT, counts) for _ in range(count)]
