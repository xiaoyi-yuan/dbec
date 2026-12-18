"""Exact fixed-molecularity test via conserved-total complex grouping (Section 4.2)."""

import argparse
import itertools
import json
import sympy as sp


def criterion(rows, q):
    w = sp.Matrix(rows)
    if q < 1 or w.rows == 0 or w.cols == 0:
        raise ValueError("Expected a nonempty matrix and q >= 1")
    if any(not a.is_Integer for a in w):
        raise ValueError("W must be an integer matrix")
    if w.rank() != w.rows:
        raise ValueError("W must have full row rank")
    n = w.cols
    groups = {}
    for total in range(1, q + 1):
        for indices in itertools.combinations_with_replacement(range(n), total):
            y = sp.zeros(n, 1)
            for i in indices:
                y[i] += 1
            key = tuple(w * y)
            groups.setdefault(key, []).append(y)
    moves = []
    for group in groups.values():
        moves.extend(y - group[0] for y in group[1:])
    v = sp.Matrix.hstack(*moves) if moves else sp.zeros(n, 0)
    pivots = v.rref()[1]
    basis = [list(map(int, v[:, i])) for i in pivots]
    for b in basis:
        assert w * sp.Matrix(b) == sp.zeros(w.rows, 1)
        assert max(sum(max(x, 0) for x in b), sum(max(-x, 0) for x in b)) <= q
    return {
        "W": rows,
        "q": q,
        "complexes": sum(map(len, groups.values())),
        "rank": len(pivots),
        "required_rank": n - w.rows,
        "realizable": len(pivots) == n - w.rows,
        "basis_moves": basis,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", help="JSON conservation matrix W, e.g. '[[1,4,6]]'")
    parser.add_argument("--q", type=int, default=2, help="Molecularity bound q >= 1")
    args = parser.parse_args()
    if args.matrix:
        print(json.dumps(criterion(json.loads(args.matrix), args.q), indent=2))
        return
    cases = [
        ([[1, 3]], 2, False),
        ([[1, 3]], 3, True),
        ([[1, 4, 6]], 2, False),
        ([[1, 4, 6]], 3, True),
        ([[1, 4, 6]], 4, True),
        ([[1, 2, 4]], 2, True),
        ([[1, 0, 1], [0, 1, 1]], 2, True),
    ]
    records = []
    for w, q, expected in cases:
        result = criterion(w, q)
        assert result["realizable"] == expected, result
        records.append(result)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
