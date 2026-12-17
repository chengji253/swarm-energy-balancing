"""A NumPy-only example. Run python demo.py to inspect a complete schedule."""

from itertools import permutations, product

import numpy as np

from heuristic import schedule
from model import Flight, Scenario, evaluate


def experiment():
    """Three drones, one demanding position, ten seconds between any two positions."""
    return Scenario(
        e=[80000] * 3,
        c=[420, 380, 380],
        travel=10 * (1 - np.eye(3)),
        nominal=80000 / (1180 / 3),
        mu=1.1,
    )


def enumerate_plans(s, q):
    """Optional tiny-case check: solve the timing LP for each of (N!)^Q plans."""
    from optimize import _durations

    for rows in product(permutations(range(s.n)), repeat=q):
        p = np.array(rows)
        h = _durations(s, p)
        if h is not None:
            yield evaluate(s, p, h).lifetime, p, h


def main():
    s = experiment()
    fixed = Flight(s).finish()
    g, p, h, result = schedule(s)
    print(f"Trade-off Q = {g.q} segments, {result.moves} moves")
    print("Segment   Positions of A B C   Hover")
    for j, (positions, seconds) in enumerate(zip(p, h), 1):
        indices = " ".join(str(i + 1) for i in positions)
        print(f"{j:>4}                   {indices}   {seconds:.2f} s")
    print(f"Fixed positions: {fixed.lifetime:.2f} s")
    print(f"HMK-HMA:         {result.lifetime:.2f} s")
    print(f"Gain:            {result.lifetime - fixed.lifetime:.2f} s")


if __name__ == "__main__":
    main()
