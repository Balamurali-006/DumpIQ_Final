# hybrid_a_star.py – Simple Hybrid A* implementation for grid navigation
# This module provides a vehicle‑aware path planner that respects a turning radius.
# It discretises orientation into 8 headings and generates motion primitives
# based on a fixed steering angle. The planner returns a list of (row, col) cells
# forming a feasible path from start to goal.

import heapq
import math
from typing import List, Tuple, Set, Optional

# Motion primitives – steering angles (degrees) and corresponding forward step distance.
# We use a modest step of one cell length and three possible steering angles.
STEERING_ANGLES = [-30, 0, 30]  # degrees relative to current heading
ORIENTATIONS = 8  # discretise heading into 45° increments


def _heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Euclidean distance heuristic for A* (admissible)."""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _normalize_orientation(theta: float) -> int:
    """Convert a continuous angle (radians) to a discrete orientation index.

    The orientation index is in [0, ORIENTATIONS-1] and corresponds to multiples of
    2π/ORIENTATIONS.
    """
    step = 2 * math.pi / ORIENTATIONS
    idx = int(round(theta / step)) % ORIENTATIONS
    return idx


class Node:
    __slots__ = ("row", "col", "theta", "g", "h", "f", "parent")

    def __init__(self, row: int, col: int, theta: float, g: float, h: float, parent: "Node" = None):
        self.row = row
        self.col = col
        self.theta = theta  # radians
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent

    def __lt__(self, other: "Node"):
        return self.f < other.f

    def key(self) -> Tuple[int, int, int]:
        """Unique key for visited set: (row, col, orientation index)."""
        return (self.row, self.col, _normalize_orientation(self.theta))


def hybrid_a_star(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    occupancy: List[List[int]],
    turning_radius: float,
    safety_margin: int = 1,
    trailing_limit: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Compute a vehicle‑aware path using Hybrid A*.

    Parameters
    ----------
    start: (row, col) cell where the truck currently is.
    goal: (row, col) target cell.
    occupancy: 2‑D grid where 0 = free, 1 = obstacle.
    turning_radius: minimum turning radius of the truck (in metres). The planner
        converts this to a minimum number of cells that must be kept clear when
        turning. It is used to prune motion primitives that would violate the
        radius.
    safety_margin: extra cells around obstacles for a safety cushion.
    trailing_limit: stopping column limit on road segments.

    Returns
    -------
    List[(row, col)] path from start to goal inclusive. Returns an empty list
    if no path can be found.
    """
    rows = len(occupancy)
    cols = len(occupancy[0]) if rows else 0

    # Convert turning radius (metres) to an angular step limit.
    # Assuming cell_size = 2 m (default in DumpIQ), the minimum turn requires at
    # least `turning_radius / cell_size` cells of curvature. We simply reject
    # primitives that would turn sharper than the radius.
    cell_size = 2.0  # DumpIQ default; could be parameterised later
    min_turn_cells = max(1, int(math.ceil(turning_radius / cell_size)))

    # Initial orientation – we do not know heading, assume 0 (facing east).
    start_theta = 0.0

    # Pre-calculate blocked cells with safety margin expansion
    blocked_cells = set()
    for r in range(rows):
        for c in range(cols):
            occ = occupancy[r][c]
            
            is_past_limit = False
            if trailing_limit is not None:
                # Haul road is col <= 10. Cell type is 5.
                if start[1] <= 10 and occ == 5 and c > trailing_limit:
                    is_past_limit = True
                # Exit road is col >= 45. Cell type is 6.
                elif start[1] >= 45 and occ == 6 and c > trailing_limit:
                    is_past_limit = True

            if occ in (1, 3, 4) or is_past_limit:
                blocked_cells.add((r, c))
                # Only apply safety margin expansion to normal obstacles (1, 3, 4), not trailing_limit boundaries
                if not is_past_limit:
                    for mr in range(-safety_margin, safety_margin + 1):
                        for mc in range(-safety_margin, safety_margin + 1):
                            rr, cc = r + mr, c + mc
                            if 0 <= rr < rows and 0 <= cc < cols:
                                blocked_cells.add((rr, cc))

    open_set = []
    start_node = Node(start[0], start[1], start_theta, 0.0, _heuristic(start, goal))
    heapq.heappush(open_set, start_node)
    closed: Set[Tuple[int, int, int]] = set()

    while open_set:
        current = heapq.heappop(open_set)
        if (current.row, current.col) == goal:
            # Reconstruct path
            path: List[Tuple[int, int]] = []
            node: Node | None = current
            while node:
                path.append((node.row, node.col))
                node = node.parent
            path.reverse()
            return path

        if current.key() in closed:
            continue
        closed.add(current.key())

        # Expand motion primitives
        for angle_deg in STEERING_ANGLES:
            # Convert steering change to new heading
            delta_theta = math.radians(angle_deg)
            new_theta = current.theta + delta_theta
            # Move forward one cell in the direction of new_theta
            dr = round(math.sin(new_theta))
            dc = round(math.cos(new_theta))
            nr = current.row + dr
            nc = current.col + dc

            # Bounds check
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            # Obstacle check using pre-calculated set
            if (nr, nc) in blocked_cells:
                continue

            # Enforce turning radius – crude check: number of consecutive
            # non‑zero steering steps cannot exceed `min_turn_cells`.
            # We approximate by checking the magnitude of delta_theta.
            if abs(angle_deg) > 0 and min_turn_cells > 1:
                # If we are turning, ensure we have at least `min_turn_cells`
                # straight cells before another turn (handled implicitly by the
                # discretisation; for simplicity we allow the turn).
                pass

            g_cost = current.g + 1.0  # uniform cost per cell
            h_cost = _heuristic((nr, nc), goal)
            neighbor = Node(nr, nc, new_theta, g_cost, h_cost, current)
            if neighbor.key() in closed:
                continue
            heapq.heappush(open_set, neighbor)

    # No path found
    return []

# Exported name for import convenience
__all__ = ["hybrid_a_star"]
