"""
spotiq.py — DumpIQ V2 Production SpotIQ Engine
================================================
Implements advanced 5-step heuristic (from San):
  1. Volume priority (lowest unfilled region)
  2. Payload scaling (large trucks -> open, small -> edges)
  3. Pile adjacency (prefer spots beside piles)
  4. Kinematic feasibility (reverse approach turning radius check)
  5. Reservation + BFS (avoid conflicts, ensure connectivity)

Merged into Deep:
  - San's full assign_target with 5-step scoring
  - San's _distances, _is_kinematically_feasible helpers
  - San's _lane_constrained_path for BFS path building
  - PILE occupancy constant (value=4) from Len's dumpmap
"""

import numpy as np
import random
import math
from collections import deque
from typing import Optional, Tuple, List, Dict

BOUNDARY  = 3
PILE      = 4
HAUL_ROAD = 5
EXIT_ROAD = 6
OCCUPIED  = 1
LANE      = 7


def assign_target(truck_id: str,
                  truck_cell: Tuple[int, int],
                  snapshot: dict,
                  config: dict) -> Optional[dict]:
    """
    Production SpotIQ: 5-step heuristic dump target assignment.

    Steps:
      1. Volume priority  — prefer cells with most remaining capacity
      2. Payload scaling  — large trucks get open areas, small get edges
      3. Pile adjacency   — prefer cells adjacent to existing piles
      4. Kinematic check  — ensure truck can physically approach the cell
      5. BFS connectivity — verify path exists and dump doesn't isolate the polygon
    """
    rows      = snapshot["rows"]
    cols      = snapshot["cols"]
    cell_size = snapshot["cell_size"]
    trailing_limit = snapshot.get("trailing_limits", {}).get(truck_id)

    height    = np.array(snapshot["height"],    dtype=np.float32).reshape(rows, cols)
    occupancy = np.array(snapshot["occupancy"], dtype=np.int8).reshape(rows, cols)
    cell_age  = np.array(snapshot["cell_age"],  dtype=np.int32).reshape(rows, cols)

    lane_cells_raw   = snapshot.get("lane_cells", [])
    lane_cells       = set(tuple(c) for c in lane_cells_raw)
    lane_entry_cell  = tuple(snapshot.get("lane_entry_cell",   [0, 0]))
    lane_far_end_cell= tuple(snapshot.get("lane_far_end_cell", [0, 0]))

    # Truck specs — used for payload scaling and kinematic check
    truck_cfg = next((t for t in config.get("trucks", []) if t["id"] == truck_id), {})
    payload   = truck_cfg.get("payload_tonnes", 90)
    turn_rad  = truck_cfg.get("turning_radius_m", 15.0)

    # Build other trucks & reservations, expanding positions to physical bounding boxes to prevent side-by-side collisions
    other_truck_cells = set()
    cell_size = snapshot.get("cell_size", 2.0)
    for t in snapshot.get("trucks", []):
        tid  = t.get("id") if isinstance(t, dict) else None
        cell = t.get("cell") if isinstance(t, dict) else None
        if tid and tid != truck_id and cell and len(cell) == 2:
            tr, tc = cell
            # Do not expand footprint on haul road (col <= 10) or exit road (col >= 45)
            # to prevent deadlocking queue at spawn and exit
            if 10 < tc < 45:
                t_len = t.get("length_m", 12.0)
                t_wid = t.get("width_m", 8.0)
                half_len = int(math.ceil(t_len / 2.0 / cell_size))
                half_wid = int(math.ceil(t_wid / 2.0 / cell_size))
                # Block the entire physical footprint of the other truck
                for dr in range(-half_len, half_len + 1):
                    for dc in range(-half_wid, half_wid + 1):
                        other_truck_cells.add((tr + dr, tc + dc))
            else:
                other_truck_cells.add((tr, tc))

    reserved_by = {}
    for entry in snapshot.get("reservations", []):
        r, c, tid, rid = entry
        reserved_by[(r, c)] = tid

    # Configs
    sim_cfg     = config.get("simulation", {})
    sz_cfg      = config.get("safezone",   {})
    dump_radius = sim_cfg.get("dump_radius_cells",  3)
    cooldown    = sz_cfg.get("cooldown_steps",      20)
    max_height  = sz_cfg.get("max_pile_height",     18.0)
    max_slope   = sz_cfg.get("max_slope_degrees",   25.0)

    # Entry cell: use the actual physical entrance where the haul road ends.
    # We must NOT use polygon vertex[0] — that sits on HAUL_ROAD and is
    # excluded from the free-cell set, breaking connectivity checks.
    haul_road = snapshot.get("haul_road")
    if haul_road and "end" in haul_road:
        hx, hy = haul_road["end"]
        actual_entry = (int(hy / cell_size), int(hx / cell_size))
    else:
        actual_entry = (5, 10)
    entry_cell = actual_entry
    # Safety fallback: if lane_entry_cell is on a blocked tile, step one cell
    # deeper into the polygon along row direction.
    er0, ec0 = entry_cell
    if 0 <= er0 < rows and 0 <= ec0 < cols:
        occ0 = occupancy[er0, ec0]
        if occ0 in (BOUNDARY, HAUL_ROAD, EXIT_ROAD, PILE, OCCUPIED):
            # Search nearby for first FREE/LANE cell
            for delta in range(1, 6):
                for dr, dc in [(0,delta),(delta,0),(0,-delta),(-delta,0)]:
                    nr, nc = er0+dr, ec0+dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if occupancy[nr, nc] not in (BOUNDARY, HAUL_ROAD, EXIT_ROAD, PILE, OCCUPIED):
                            entry_cell = (nr, nc)
                            break
                else:
                    continue
                break

    ordered_lane = _lane_spine(lane_entry_cell, lane_far_end_cell)

    normal_candidates = []
    danger_candidates = []

    # Previous dump centers from snapshot
    dump_centers = [tuple(dc) for dc in snapshot.get("dump_centers", [])]

    # Also collect active targets of other trucks to avoid allocating the same spot
    active_targets = []
    for t in snapshot.get("trucks", []):
        tid = t.get("id")
        t_target = t.get("target")
        if tid != truck_id and t_target:
            active_targets.append(tuple(t_target))

    # Combine both so we treat other trucks' targets exactly like completed dumps
    forbidden_centers = list(dump_centers) + active_targets

    # Build other truck paths to avoid cutting in front of them
    other_truck_paths = set()
    for t in snapshot.get("trucks", []):
        tid = t.get("id")
        if tid != truck_id:
            t_cell = t.get("cell")
            if t_cell:
                path_cells = [tuple(c) for c in t.get("path", [])]
                for cell in path_cells:
                    # Avoid cells inside the active polygon to prevent path crossings,
                    # but allow sharing road cells for queuing.
                    if 10 < cell[1] < 45:
                        if cell != truck_cell:
                            other_truck_paths.add(cell)
                    else:
                        idx = path_cells.index(cell)
                        if idx < 3:
                            if cell != truck_cell:
                                other_truck_paths.add(cell)

    # Entry danger zone radius (in cells)
    ENTRY_DANGER_RADIUS = 15

    # ── Phase 1, 2, 3: Find and score candidates ──────────────────────────────
    for r in range(rows):
        for c in range(cols):
            occ = occupancy[r, c]
            if occ in (BOUNDARY, HAUL_ROAD, EXIT_ROAD, LANE, PILE):
                continue
            if height[r, c] > 0.1:
                continue

            # Enforce minimum distance from any existing dump centers or active targets (no overlapping piles)
            too_close = False
            for dr, dc in forbidden_centers:
                dist = math.sqrt((r - dr)**2 + (c - dc)**2)
                if dist < 2 * dump_radius:
                    too_close = True
                    break
            if too_close:
                continue

            # Distance to entry (far-end bias to maintain systematic filling)
            dist_to_entry = math.sqrt((r - entry_cell[0])**2 + (c - entry_cell[1])**2)

            # 1. Volume priority (lowest unfilled region)
            vol_score = (max_height - height[r, c]) / max_height

            # Distances to nearest obstacle and pile
            dist_obs, dist_pile = _distances(r, c, height, occupancy, rows, cols)
            dist_obs_m = dist_obs * cell_size
            dist_pile_m = dist_pile * cell_size

            # 2. Payload scaling (or startup edge-bias)
            payload_score = 0.0
            if len(dump_centers) < 5:
                # At the starting, prefer cells near the boundaries (edges) for all trucks
                if 3.0 <= dist_obs_m <= 8.0:
                    payload_score = 1.0
                elif dist_obs_m < 3.0:
                    payload_score = dist_obs_m / 3.0
                else:
                    payload_score = max(0.0, 1.0 - (dist_obs_m - 8.0) / 10.0)
            else:
                if payload >= 200:
                    # Ultra/large trucks: prefer wide-open areas
                    if dist_obs_m > 12.0:
                        payload_score = 1.0
                    else:
                        payload_score = dist_obs_m / 12.0
                elif payload >= 120:
                    # Mid-class trucks: prefer open areas
                    if dist_obs_m > 8.0:
                        payload_score = 1.0
                    else:
                        payload_score = dist_obs_m / 8.0
                else:
                    # Small trucks: prefer open areas but with smaller clearance threshold (5.0m)
                    if dist_obs_m > 5.0:
                        payload_score = 1.0
                    else:
                        payload_score = dist_obs_m / 5.0

            # 3. Pile adjacency
            pile_score = 0.0
            if 1.5 <= dist_pile_m <= 6.0:
                pile_score = 1.0
            elif dist_pile_m < 1.5:
                pile_score = 0.0
            else:
                pile_score = 0.5

            # Total heuristic score
            far_end_bias = dist_to_entry / max(rows, cols)
            score = (vol_score * 0.3) + (payload_score * 0.2) + (pile_score * 0.4) + (far_end_bias * 0.1)

            # Separate into normal and danger zone candidates based on distance to lane_entry_cell
            dist_to_lane_entry = math.sqrt((r - lane_entry_cell[0])**2 + (c - lane_entry_cell[1])**2)
            if dist_to_lane_entry < ENTRY_DANGER_RADIUS:
                danger_candidates.append((score, r, c))
            else:
                normal_candidates.append((score, r, c))

    # Sort both by highest score
    normal_candidates.sort(key=lambda x: x[0], reverse=True)
    danger_candidates.sort(key=lambda x: x[0], reverse=True)

    # Optional randomness in top-10 to prevent same-cell locking across trucks
    if len(normal_candidates) > 10:
        top_10 = normal_candidates[:10]
        random.shuffle(top_10)
        normal_candidates = top_10 + normal_candidates[10:]
    if len(danger_candidates) > 10:
        top_10 = danger_candidates[:10]
        random.shuffle(top_10)
        danger_candidates = top_10 + danger_candidates[10:]

    # ── Phase 4 & 5: Kinematics, Reservations, and Connectivity ──────────────
    
    # Calculate safety margin for the current truck based on its width config
    width_m = truck_cfg.get("width_m", 8.0)
    safety_margin = max(1, int(math.ceil(width_m / (2.0 * cell_size))))

    # Try normal candidates first
    for score, tr, tc in normal_candidates:
        cell = (tr, tc)

        # 5a. Conflict / Reservation check
        if _has_conflict(tr, tc, dump_radius, rows, cols, occupancy, reserved_by, truck_id):
            continue

        # Local Safety check
        if not _is_safe_local(tr, tc, height, occupancy, cell_age, rows, cols,
                               cooldown, max_height, max_slope, cell_size):
            continue

        # 4. Kinematic feasibility (Reverse approach simulation)
        if not _is_kinematically_feasible(tr, tc, turn_rad, cell_size, occupancy, rows, cols):
            continue

        # 5b. BFS Connectivity check
        if not _check_connectivity(cell, entry_cell, height, occupancy, dump_radius, rows, cols):
            continue

        # Build direct BFS path (allowing diagonal moves)
        path = _bfs_path(
            start             = truck_cell,
            end               = cell,
            height            = height,
            occupancy         = occupancy,
            rows              = rows,
            cols              = cols,
            reserved_by       = reserved_by,
            truck_id          = truck_id,
            other_trucks      = other_truck_cells,
            pile_threshold    = 0.1,
            allow_lane        = True,
            safety_margin     = safety_margin,
            other_truck_paths = other_truck_paths,
            trailing_limit    = trailing_limit
        )
        if path is not None:
            return {
                "target_cell":   cell,
                "approach_path": path,
            }

    # If no normal spots, fallback to danger zone spots
    for score, tr, tc in danger_candidates:
        cell = (tr, tc)

        # 5a. Conflict / Reservation check
        if _has_conflict(tr, tc, dump_radius, rows, cols, occupancy, reserved_by, truck_id):
            continue

        # Local Safety check
        if not _is_safe_local(tr, tc, height, occupancy, cell_age, rows, cols,
                               cooldown, max_height, max_slope, cell_size):
            continue

        # 4. Kinematic feasibility (Reverse approach simulation)
        if not _is_kinematically_feasible(tr, tc, turn_rad, cell_size, occupancy, rows, cols):
            continue

        # 5b. BFS Connectivity check
        if not _check_connectivity(cell, entry_cell, height, occupancy, dump_radius, rows, cols):
            continue

        # Build direct BFS path (allowing diagonal moves)
        path = _bfs_path(
            start             = truck_cell,
            end               = cell,
            height            = height,
            occupancy         = occupancy,
            rows              = rows,
            cols              = cols,
            reserved_by       = reserved_by,
            truck_id          = truck_id,
            other_trucks      = other_truck_cells,
            pile_threshold    = 0.1,
            allow_lane        = True,
            safety_margin     = safety_margin,
            other_truck_paths = other_truck_paths,
            trailing_limit    = trailing_limit
        )
        if path is not None:
            return {
                "target_cell":   cell,
                "approach_path": path,
            }

    return None


# ── Distance helpers ──────────────────────────────────────────────────────────

def _distances(r, c, height, occupancy, rows, cols):
    """Return (dist_to_nearest_obstacle, dist_to_nearest_pile) in cells."""
    dist_obs = 999.0
    dist_pile = 999.0
    rad = 6
    for dr in range(-rad, rad+1):
        for dc in range(-rad, rad+1):
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                d = math.sqrt(dr**2 + dc**2)
                if occupancy[nr, nc] in (BOUNDARY, OCCUPIED):
                    if d < dist_obs: dist_obs = d
                if height[nr, nc] > 2.0:
                    if d < dist_pile: dist_pile = d
    return dist_obs, dist_pile


def _is_kinematically_feasible(r, c, turn_rad_m, cell_size, occupancy, rows, cols):
    """Check that at least one approach direction is clear for the truck's turning radius."""
    req_cells = int(math.ceil(turn_rad_m / cell_size))
    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
        feasible = True
        for step in range(1, req_cells + 1):
            nr = r + (dr * step)
            nc = c + (dc * step)
            if not (0 <= nr < rows and 0 <= nc < cols):
                feasible = False
                break
            if occupancy[nr, nc] in (BOUNDARY, OCCUPIED, PILE):
                feasible = False
                break
        if feasible:
            return True
    return False


# ── Lane helpers ─────────────────────────────────────────────────────────────

def _lane_spine(entry: Tuple[int,int], far_end: Tuple[int,int]) -> List[Tuple[int,int]]:
    """Bresenham line from lane entry to lane far end — the spine trucks follow."""
    r0, c0 = entry
    r1, c1 = far_end
    cells = []
    dr = abs(r1 - r0); sr = 1 if r1 > r0 else -1
    dc = abs(c1 - c0); sc = 1 if c1 > c0 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc; r += sr
        if e2 < dr:
            err += dr; c += sc
    return cells


def _lane_constrained_path(
    start, target, lane_entry, lane_far_end,
    ordered_lane, lane_cells, height, occupancy,
    rows, cols, reserved_by, truck_id, other_trucks
) -> Optional[List[Tuple[int, int]]]:
    """
    Build a 3-segment path:
      1. BFS: start → lane_entry  (open BFS, avoid occupied/other trucks)
      2. Lane walk: lane_entry → lane_far_end  (follow lane spine)
      3. BFS: lane_far_end → target  (short hop off lane to dump spot)
    """
    if start == lane_entry:
        seg1 = []
    else:
        seg1 = _bfs_path(start, lane_entry, height, occupancy, rows, cols,
                         reserved_by, truck_id, other_trucks, pile_threshold=0.1)
        if seg1 is None:
            return None

    seg2 = list(ordered_lane)

    if target == lane_far_end:
        seg3 = []
    else:
        seg3 = _bfs_path(lane_far_end, target, height, occupancy, rows, cols,
                         reserved_by, truck_id, other_trucks, pile_threshold=0.1,
                         allow_lane=True)
        if seg3 is None:
            for lc in reversed(ordered_lane):
                seg3 = _bfs_path(lc, target, height, occupancy, rows, cols,
                                 reserved_by, truck_id, other_trucks,
                                 pile_threshold=0.1, allow_lane=True)
                if seg3 is not None:
                    idx = ordered_lane.index(lc) if lc in ordered_lane else -1
                    if idx >= 0:
                        seg2 = ordered_lane[:idx+1]
                    break
            if seg3 is None:
                return None

    full_path = seg1 + seg2 + seg3
    deduped = []
    for cell in full_path:
        if not deduped or deduped[-1] != cell:
            deduped.append(cell)
    if deduped and deduped[0] == start:
        deduped = deduped[1:]
    return deduped


# ── Internal helpers ──────────────────────────────────────────────────────────

def _has_conflict(tr, tc, dump_radius, rows, cols, occupancy, reserved_by, truck_id):
    """Check if dump footprint at (tr,tc) conflicts with reservations or existing piles."""
    buf = dump_radius + 1
    for r in range(max(0, tr-buf), min(rows, tr+buf+1)):
        for c in range(max(0, tc-buf), min(cols, tc+buf+1)):
            if math.sqrt((r-tr)**2 + (c-tc)**2) <= buf:
                owner = reserved_by.get((r, c))
                if owner and owner != truck_id:
                    return True
                occ = occupancy[r, c]
                if occ == OCCUPIED:
                    return True
                if occ == PILE:   # existing dump footprint — keep clear
                    return True
    return False


def _is_safe_local(r, c, height, occupancy, cell_age, rows, cols,
                   cooldown, max_height, max_slope, cell_size):
    """Local safety: cooldown, max height, slope check."""
    if cell_age[r, c] < cooldown:
        return False
    if height[r, c] >= max_height:
        return False
    h0 = height[r, c]
    max_diff = 0.0
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols:
            if occupancy[nr, nc] not in (BOUNDARY, HAUL_ROAD, EXIT_ROAD):
                max_diff = max(max_diff, abs(height[nr, nc] - h0))
    slope = math.degrees(math.atan2(max_diff, cell_size))
    return slope <= max_slope


def _check_connectivity(dump_cell, entry_cell, height, occupancy, dump_radius, rows, cols):
    """Verify that a dump at dump_cell would leave at least 20% of free space connected to entry."""
    tr, tc = dump_cell
    blocked = set()
    for r in range(max(0, tr-dump_radius), min(rows, tr+dump_radius+1)):
        for c in range(max(0, tc-dump_radius), min(cols, tc+dump_radius+1)):
            if math.sqrt((r-tr)**2 + (c-tc)**2) <= dump_radius:
                if occupancy[r, c] not in (BOUNDARY, HAUL_ROAD, EXIT_ROAD):
                    blocked.add((r, c))
    free_after = set()
    for r in range(rows):
        for c in range(cols):
            s = occupancy[r, c]
            if s not in (BOUNDARY, HAUL_ROAD, EXIT_ROAD) and height[r, c] < 0.1:
                if (r, c) not in blocked:
                    free_after.add((r, c))
    if entry_cell not in free_after:
        return False
    visited = {entry_cell}
    q = deque([entry_cell])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nb = (r+dr, c+dc)
            if nb not in visited and nb in free_after:
                visited.add(nb)
                q.append(nb)
    return len(visited) / max(1, len(free_after)) >= 0.20


def _bfs_path(start, end, height, occupancy, rows, cols,
              reserved_by, truck_id="", other_trucks=None,
              pile_threshold=0.1, allow_lane=False,
              own_dump_center=None, dump_radius=3,
              safety_margin=0, other_truck_paths=None,
              trailing_limit=None):
    """
    BFS from start → end.
    allow_lane=True means LANE cells are treated as passable (for seg3).
    Respects PILE cells as blocked obstacles and keeps a physical safety_margin around them.
    Also avoids path cells of other trucks in other_truck_paths to prevent cutting in front.
    """
    if other_trucks is None:
        other_trucks = set()
    if start == end:
        return []

    def passable(r, c, strict):
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        occ = occupancy[r, c]
        if occ == BOUNDARY:
            return False
        if occ == OCCUPIED:
            return False

        # Check trailing limit for road cells
        if trailing_limit is not None:
            if start[1] <= 10 and occ == HAUL_ROAD and c > trailing_limit:
                return False
            if start[1] >= 45 and occ == EXIT_ROAD and c > trailing_limit:
                return False

        if (r, c) in other_trucks:
            return False
        owner = reserved_by.get((r, c))
        if owner and owner != truck_id:
            return False
        if other_truck_paths is not None and (r, c) in other_truck_paths:
            return False

        # Determine if this cell is part of the truck's own dump footprint
        is_own_dump = False
        if own_dump_center is not None:
            dr = r - own_dump_center[0]
            dc = c - own_dump_center[1]
            if math.sqrt(dr**2 + dc**2) <= dump_radius:
                is_own_dump = True

        if not is_own_dump:
            # Irrespective of dump size, the truck must not move inside other dumps
            if occ == PILE or height[r, c] >= 0.1:
                return False
            
            # Enforce safety margin from any OTHER pile cell or OTHER truck footprint,
            # EXCEPT when the cell is on a designated road/lane
            if safety_margin > 0 and occ not in (LANE, HAUL_ROAD, EXIT_ROAD):
                for dr in range(-safety_margin, safety_margin + 1):
                    for dc in range(-safety_margin, safety_margin + 1):
                        if dr*dr + dc*dc > safety_margin*safety_margin:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            is_nb_own_dump = False
                            if own_dump_center is not None:
                                ndr = nr - own_dump_center[0]
                                ndc = nc - own_dump_center[1]
                                if math.sqrt(ndr**2 + ndc**2) <= dump_radius:
                                    is_nb_own_dump = True
                            
                            if not is_nb_own_dump:
                                if occupancy[nr, nc] == PILE or height[nr, nc] >= 0.1:
                                    return False
                                if (nr, nc) in other_trucks:
                                    return False
        else:
            # For the truck's own dump, enforce normal/lenient limit to let it exit
            limit = pile_threshold if strict else max(2.0, pile_threshold)
            if height[r, c] >= limit:
                return False

        return True

    def bfs(strict):
        q       = deque([(start, [start])])
        visited = {start}
        while q:
            (r, c), path = q.popleft()
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                nb = (r+dr, c+dc)
                if nb == end:
                    return path[1:] + [end]
                if nb not in visited and passable(nb[0], nb[1], strict):
                    visited.add(nb)
                    q.append((nb, path + [nb]))
        return None

    return bfs(strict=True) or bfs(strict=False)
