import sys
import os
import json
import numpy as np
from collections import deque
import math

# Add directories to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dumpmap_server")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "truck_agent_server")))

from dumpmap import DumpMap, BOUNDARY, FREE, OCCUPIED, PILE
from spotiq import _distances, _is_kinematically_feasible, _check_connectivity, _has_conflict, _is_safe_local

# Load config
config_path = os.path.join(os.path.dirname(__file__), "..", "config", "dump_config.json")
with open(config_path) as f:
    config = json.load(f)

# Initialize DumpMap
dumpmap = DumpMap(config)

# Simulate state
trucks = [
    {"id": "T01", "cell": [5, 0], "state": "HAUL_ROAD", "length_m": 15.6, "width_m": 9.7},
    {"id": "T02", "cell": [20, 20], "state": "APPROACHING", "length_m": 14.5, "width_m": 8.5},
    {"id": "T03", "cell": [30, 30], "state": "APPROACHING", "target": [42, 48], "path": [], "length_m": 12.5, "width_m": 7.2}
]

# Set positions in dumpmap occupancy
dumpmap.set_truck_position("T01", None, (5, 0))
dumpmap.set_truck_position("T02", None, (20, 20))
dumpmap.set_truck_position("T03", None, (30, 30))

snapshot = dumpmap.to_snapshot()
snapshot["trucks"] = trucks
snapshot["haul_road"] = config["dump_polygon"]["haul_road"]

# Run assign_target manually with debug tracing
truck_id = "T01"
truck_cell = (5, 0)

rows = snapshot["rows"]
cols = snapshot["cols"]
cell_size = snapshot["cell_size"]

height = np.array(snapshot["height"], dtype=np.float32).reshape(rows, cols)
occupancy = np.array(snapshot["occupancy"], dtype=np.int8).reshape(rows, cols)
cell_age = np.array(snapshot["cell_age"], dtype=np.int32).reshape(rows, cols)

lane_cells_raw = snapshot.get("lane_cells", [])
lane_cells = set(tuple(c) for c in lane_cells_raw)
lane_entry_cell = tuple(snapshot.get("lane_entry_cell", [0, 0]))
lane_far_end_cell = tuple(snapshot.get("lane_far_end_cell", [0, 0]))

truck_cfg = next((t for t in config.get("trucks", []) if t["id"] == truck_id), {})
payload = truck_cfg.get("payload_tonnes", 90)
turn_rad = truck_cfg.get("turning_radius_m", 15.0)

# Build other truck cells
other_truck_cells = set()
for t in trucks:
    tid = t.get("id")
    cell = t.get("cell")
    if tid != truck_id and cell:
        tr, tc = cell
        if 10 < tc < 45:
            t_len = t.get("length_m", 12.0)
            t_wid = t.get("width_m", 8.0)
            half_len = int(np.ceil(t_len / 2.0 / cell_size))
            half_wid = int(np.ceil(t_wid / 2.0 / cell_size))
            for dr in range(-half_len, half_len + 1):
                for dc in range(-half_wid, half_wid + 1):
                    other_truck_cells.add((tr + dr, tc + dc))
        else:
            other_truck_cells.add((tr, tc))

reserved_by = {}

# Compute actual entrance cell
haul_road = snapshot.get("haul_road")
if haul_road and "end" in haul_road:
    hx, hy = haul_road["end"]
    actual_entry = (int(hy / cell_size), int(hx / cell_size))
else:
    actual_entry = (5, 10)

entry_cell = actual_entry
er0, ec0 = entry_cell
if 0 <= er0 < rows and 0 <= ec0 < cols:
    occ0 = occupancy[er0, ec0]
    if occ0 in (BOUNDARY, 5, 6, 4, 1): # BOUNDARY, HAUL_ROAD, EXIT_ROAD, PILE, OCCUPIED
        for delta in range(1, 6):
            for dr, dc in [(0,delta),(delta,0),(0,-delta),(-delta,0)]:
                nr, nc = er0+dr, ec0+dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if occupancy[nr, nc] not in (BOUNDARY, 5, 6, 4, 1):
                        entry_cell = (nr, nc)
                        break
            else:
                continue
            break

print("Actual entrance:", actual_entry)
print("Resolved entry_cell:", entry_cell)
print("Occupancy at entry_cell:", occupancy[entry_cell[0], entry_cell[1]])

# Generate candidates
normal_candidates = []
dump_radius = config["simulation"]["dump_radius_cells"]
max_height = config["safezone"]["max_pile_height"]
max_slope = config["safezone"]["max_slope_degrees"]

for r in range(rows):
    for c in range(cols):
        occ = occupancy[r, c]
        if occ in (BOUNDARY, 5, 6, 7, 4): # BOUNDARY, HAUL_ROAD, EXIT_ROAD, LANE, PILE
            continue
        if height[r, c] > 0.1:
            continue
        too_close = False
        dist_to_entry = np.sqrt((r - entry_cell[0])**2 + (c - entry_cell[1])**2)
        vol_score = (max_height - height[r, c]) / max_height
        dist_obs, dist_pile = _distances(r, c, height, occupancy, rows, cols)
        dist_obs_m = dist_obs * cell_size
        
        # Prefer edge-bias for start
        payload_score = 1.0 if 3.0 <= dist_obs_m <= 8.0 else 0.5
        far_end_bias = dist_to_entry / max(rows, cols)
        score = (vol_score * 0.3) + (payload_score * 0.2) + (far_end_bias * 0.1)
        
        dist_to_lane_entry = np.sqrt((r - entry_cell[0])**2 + (c - entry_cell[1])**2)
        if dist_to_lane_entry >= 15: # Not in danger zone
            normal_candidates.append((score, r, c))

normal_candidates.sort(key=lambda x: x[0], reverse=True)
print(f"Total normal candidates: {len(normal_candidates)}")

width_m = truck_cfg.get("width_m", 8.0)
safety_margin = max(1, int(np.ceil(width_m / (2.0 * cell_size))))

def debug_bfs_path(start, end, height, occupancy, rows, cols,
              reserved_by, truck_id="", other_trucks=None,
              pile_threshold=0.1, allow_lane=False,
              own_dump_center=None, dump_radius=3,
              safety_margin=0, other_truck_paths=None,
              trailing_limit=None):
    if other_trucks is None:
        other_trucks = set()
    if start == end:
        return []

    LANE = 7
    HAUL_ROAD = 5
    EXIT_ROAD = 6
    PILE = 4
    BOUNDARY = 3
    OCCUPIED = 1

    def passable(r, c, strict):
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        occ = occupancy[r, c]
        if occ == BOUNDARY:
            return False
        if occ == OCCUPIED:
            return False

        if (r, c) in other_trucks:
            return False
        owner = reserved_by.get((r, c))
        if owner and owner != truck_id:
            return False
        if other_truck_paths is not None and (r, c) in other_truck_paths:
            return False

        is_own_dump = False
        if own_dump_center is not None:
            dr = r - own_dump_center[0]
            dc = c - own_dump_center[1]
            if math.sqrt(dr**2 + dc**2) <= dump_radius:
                is_own_dump = True

        if not is_own_dump:
            if occ == PILE or height[r, c] >= 0.1:
                return False
            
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
                if nb not in visited:
                    is_p = passable(nb[0], nb[1], strict)
                    if is_p:
                        visited.add(nb)
                        q.append((nb, path + [nb]))
                    else:
                        if nb[1] <= 15 and nb[0] <= 15:
                            # Print only for the first few steps from start
                            if len(path) <= 6:
                                print(f"    Blocked neighbor {nb} at path len {len(path)}: occ={occupancy[nb[0], nb[1]]}")
        return None

    return bfs(strict=True) or bfs(strict=False)

# Check top candidate
for score, tr, tc in normal_candidates[:1]:
    cell = (tr, tc)
    print(f"\nChecking candidate: {cell} (score: {score:.3f})")
    
    path = debug_bfs_path(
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
        other_truck_paths = set(),
        trailing_limit    = None
    )
    if path is None:
        print("-> Rejected by: _bfs_path (path blocked)")
    else:
        print(f"-> Path found! Length: {len(path)}")
