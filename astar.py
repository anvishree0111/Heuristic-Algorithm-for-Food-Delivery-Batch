"""A small, dependency-free A* planner for one food-delivery batch.

The public API is :func:`plan_delivery`::

    route, total_distance, history = plan_delivery(locations)

``locations`` is a mapping from location labels to ``(x, y)`` coordinates.
The depot must be named ``"R"`` and the example customers ``"A"`` through
``"E"`` are required.  Additional customer labels are allowed, which keeps
the planner useful for batches larger than the example.

``route`` is a list beginning and ending with ``"R"``.  ``total_distance``
is the Euclidean length of that route.  ``history`` contains every state that
was actually removed from the A* priority queue and accepted for expansion,
including the initial and final states.  Each history item has these keys:

``current``
    Current location label.
``visited``
    A :class:`frozenset` of customers already visited.
``path``
    The route prefix reaching this state, as a list of labels.
``g`` / ``h`` / ``f``
    Cost so far, MST heuristic, and ``g + h`` respectively.

The heuristic adds the cheapest current-to-unvisited connection, a
minimum-spanning-tree cost over the unvisited customers, and the cheapest
unvisited-to-depot connection.  It is computed by Prim's algorithm and is
admissible because every complete route must include all three kinds of work.
"""

from collections.abc import Mapping
import heapq
import math


REQUIRED_LABELS = frozenset({"R", "A", "B", "C", "D", "E"})
DEPOT = "R"


def _normalise_locations(locations: Mapping[str, object]) -> dict[str, tuple[float, float]]:
    """Validate and copy a locations mapping into numeric coordinate pairs."""

    if not isinstance(locations, Mapping):
        raise TypeError("locations must be a mapping of labels to (x, y) coordinates")

    missing = sorted(REQUIRED_LABELS.difference(locations))
    if missing:
        raise ValueError("locations is missing required labels: " + ", ".join(missing))

    normalised: dict[str, tuple[float, float]] = {}
    for label, coordinate in locations.items():
        if not isinstance(label, str) or not label:
            raise ValueError("location labels must be non-empty strings")

        if isinstance(coordinate, (str, bytes)):
            raise ValueError(f"coordinates for {label!r} must be a pair of finite numbers")

        try:
            if len(coordinate) != 2:  # type: ignore[arg-type]
                raise ValueError
            x, y = coordinate  # type: ignore[misc]
        except (TypeError, ValueError):
            raise ValueError(
                f"coordinates for {label!r} must be a pair of finite numbers"
            ) from None

        # float() accepts integer, float, and Decimal values while the explicit
        # bool check prevents True/False from silently becoming coordinates.
        if isinstance(x, bool) or isinstance(y, bool):
            raise ValueError(f"coordinates for {label!r} must be finite numbers")
        try:
            numeric_x = float(x)
            numeric_y = float(y)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"coordinates for {label!r} must be finite numbers") from None

        if not math.isfinite(numeric_x) or not math.isfinite(numeric_y):
            raise ValueError(f"coordinates for {label!r} must be finite numbers")
        normalised[label] = (numeric_x, numeric_y)

    return normalised


def euclidean_distance(
    first: tuple[float, float], second: tuple[float, float]
) -> float:
    """Return the Euclidean distance between two two-dimensional points."""

    return math.hypot(first[0] - second[0], first[1] - second[1])


def _distance(
    first_label: str,
    second_label: str,
    locations: Mapping[str, tuple[float, float]],
) -> float:
    """Return the distance between two named locations."""

    return euclidean_distance(locations[first_label], locations[second_label])


def mst_heuristic(
    locations: Mapping[str, object],
    current: str,
    visited: frozenset[str] | set[str] = frozenset(),
) -> float:
    """Return the admissible Prim/MST lower bound for an A* state.

    ``visited`` contains customer labels already delivered to.  When customers
    remain, the bound is the cheapest connection from ``current`` to one
    unvisited customer, plus an MST over all unvisited customers, plus the
    cheapest connection from an unvisited customer back to ``R``.  It does not
    assume that a particular customer order will be used.
    """

    checked_locations = _normalise_locations(locations)
    if current not in checked_locations:
        raise ValueError(f"unknown current location: {current!r}")

    customers = set(checked_locations) - {DEPOT}
    visited_customers = set(visited)
    unknown_visited = visited_customers - customers
    if unknown_visited:
        unknown = ", ".join(sorted(unknown_visited))
        raise ValueError(f"visited contains unknown customer labels: {unknown}")

    remaining = customers - visited_customers
    if not remaining:
        return _distance(current, DEPOT, checked_locations)

    first_connection = min(
        _distance(current, customer, checked_locations) for customer in remaining
    )
    last_connection = min(
        _distance(customer, DEPOT, checked_locations) for customer in remaining
    )
    # This is a lower bound because every completion must make these two
    # connections and must connect all remaining customers.  The MST uses the
    # cheapest possible connections without imposing an order.
    return first_connection + _mst_cost(remaining, checked_locations) + last_connection


def _mst_cost(
    labels: set[str], locations: Mapping[str, tuple[float, float]]
) -> float:
    """Return the Prim-style MST cost for a set of customer labels."""

    if len(labels) < 2:
        return 0.0

    # Prim's algorithm on the complete Euclidean graph.  Sorting candidates
    # makes equal-distance cases deterministic, including overlapping points.
    ordered_labels = sorted(labels)
    tree_nodes = {ordered_labels[0]}
    total = 0.0
    while tree_nodes != labels:
        best_label: str | None = None
        best_edge = math.inf
        for source in sorted(tree_nodes):
            for target in sorted(labels - tree_nodes):
                edge = _distance(source, target, locations)
                if edge < best_edge or (
                    edge == best_edge and (best_label is None or target < best_label)
                ):
                    best_edge = edge
                    best_label = target
        assert best_label is not None
        tree_nodes.add(best_label)
        total += best_edge

    return total


def plan_delivery(
    locations: Mapping[str, object],
) -> tuple[list[str], float, list[dict[str, object]]]:
    """Find an optimal batch route with A*.

    Args:
        locations: Mapping of location labels to finite ``(x, y)`` coordinates.
            ``R`` and ``A`` through ``E`` are required; extra labels are
            treated as additional customers.

    Returns:
        ``(route, total_distance, history)``.  The route starts at ``R``,
        visits every customer exactly once, and ends at ``R``.  History is in
        expansion order and stores ``current``, ``visited``, ``path``, ``g``,
        ``h``, and ``f`` for each accepted state.

    Raises:
        TypeError: If ``locations`` is not a mapping.
        ValueError: If labels or coordinates are invalid.
    """

    checked_locations = _normalise_locations(locations)
    customers = tuple(sorted(set(checked_locations) - {DEPOT}))
    all_customers = frozenset(customers)

    # Heap entries include a monotonically increasing counter so Python never
    # needs to compare frozensets or paths when f/g values tie.
    counter = 0
    start_visited = frozenset()
    start_h = mst_heuristic(checked_locations, DEPOT, start_visited)
    start_path = [DEPOT]
    heap: list[tuple[float, int, float, str, frozenset[str], list[str]]] = [
        (start_h, counter, 0.0, DEPOT, start_visited, start_path)
    ]
    best_cost: dict[tuple[str, frozenset[str]], float] = {
        (DEPOT, start_visited): 0.0
    }
    history: list[dict[str, object]] = []

    while heap:
        f_score, _tie_breaker, g_score, current, visited, path = heapq.heappop(heap)
        state = (current, visited)
        known_best = best_cost.get(state)
        if known_best is None or g_score > known_best:
            # A cheaper path to this same state was discovered after this entry
            # was queued; it is stale and therefore not an expansion.
            continue

        h_score = mst_heuristic(checked_locations, current, visited)
        # Recompute f for the record to avoid carrying any stale arithmetic.
        f_score = g_score + h_score
        history.append(
            {
                "current": current,
                "visited": visited,
                "path": list(path),
                "g": g_score,
                "h": h_score,
                "f": f_score,
            }
        )

        if current == DEPOT and visited == all_customers:
            return list(path), g_score, history

        if visited == all_customers:
            # The only legal final move is the return to the depot.  Keeping
            # this explicit makes the goal condition visible and auditable.
            next_visited = visited
            next_current = DEPOT
            next_g = g_score + _distance(current, DEPOT, checked_locations)
            next_path = path + [DEPOT]
            next_state = (next_current, next_visited)
            if next_g < best_cost.get(next_state, math.inf):
                best_cost[next_state] = next_g
                counter += 1
                next_h = mst_heuristic(checked_locations, next_current, next_visited)
                heapq.heappush(
                    heap,
                    (
                        next_g + next_h,
                        counter,
                        next_g,
                        next_current,
                        next_visited,
                        next_path,
                    ),
                )
            continue

        for customer in customers:
            if customer in visited:
                continue
            next_visited = visited | {customer}
            next_g = g_score + _distance(current, customer, checked_locations)
            next_state = (customer, next_visited)
            if next_g >= best_cost.get(next_state, math.inf):
                continue

            best_cost[next_state] = next_g
            next_path = path + [customer]
            counter += 1
            next_h = mst_heuristic(checked_locations, customer, next_visited)
            heapq.heappush(
                heap,
                (
                    next_g + next_h,
                    counter,
                    next_g,
                    customer,
                    next_visited,
                    next_path,
                ),
            )

    # With a finite complete Euclidean graph, the loop always has a solution.
    # This guard keeps the failure mode explicit if the implementation changes.
    raise RuntimeError("A* search exhausted without finding a delivery route")


# Friendly aliases for small app.py integrations and teaching examples.
a_star = plan_delivery
a_star_search = plan_delivery
astar = plan_delivery


__all__ = [
    "DEPOT",
    "REQUIRED_LABELS",
    "a_star",
    "a_star_search",
    "astar",
    "euclidean_distance",
    "mst_heuristic",
    "plan_delivery",
]
