"""
truck_agent.py — DumpIQ V2 Truck Agent  [Merged: Deep + San + Len]
====================================================================
Self-contained autonomous truck that:
  1. Pulls full snapshot from DumpMap (port 8000) once per cycle
  2. Runs SpotIQ locally on the snapshot (no per-cell network calls)
  3. POSTs reservation / dump / position updates to 8000
  4. Repeats independently in its own thread

States: HAUL_ROAD → STAGING → APPROACHING → DUMPING → EXITING → DONE → (loop)

Merge sources:
  Deep : _is_move_safe (Euclidean safe-distance check on haul road)
  San  : _pilenet_scan_and_repath (obstacle scan & repath), L-shaped haul path,
         PileNet calls in APPROACHING and EXITING, target/path in _report_position
  Len  : width_m + length_m in _report_position (needed for server rendering)
"""

import time
import math
import threading
import requests
from typing import Optional, Tuple, List

from spotiq import assign_target
from hybrid_a_star import hybrid_a_star

DUMPMAP_URL = "http://localhost:8000"

# How long each simulation step takes (seconds)
STEP_INTERVAL = 0.15


class TruckAgent:
    def __init__(self, cfg: dict, config: dict):
        self.id             = cfg["id"]
        self.payload        = cfg["payload_tonnes"]
        self.width_m        = cfg["width_m"]
        self.length_m       = cfg["length_m"]
        self.turning_radius = cfg.get("turning_radius_m", 15.0)
        self.color          = cfg.get("color", [200, 200, 200])
        self.truck_class    = cfg.get("class", "unknown")
        self.config         = config

        # Sim config
        sim_cfg             = config.get("simulation", {})
        self.dump_radius     = sim_cfg.get("dump_radius_cells", 3)

        # Grid params
# --- Revised safety‑margin calculation ---
        cell_size = config["grid"]["cell_size"]
        # Use a larger divisor (3 × cell_size) → smaller margin.
        # Clamp to a max of 3 cells, min of 1 cell.
        # margin = min(3, max(1, ceil(width_m / (3 * cell_size))))
        raw_margin = math.ceil(self.width_m / (3.0 * cell_size))
        self.safety_margin = max(1, min(3, int(raw_margin)))
        hr_cfg              = config["dump_polygon"].get("haul_road", {"start": [0, 10]})
        sx, sy              = hr_cfg["start"]
        spawn_row           = int(sy / cell_size)
        spawn_col           = int(sx / cell_size)

        # Staging cell is end of haul road
        hr_end              = config["dump_polygon"].get("haul_road", {"end": [20, 10]})["end"]
        self.staging_cell: Tuple[int,int] = (int(hr_end[1] / cell_size), int(hr_end[0] / cell_size))

        # Stagger trucks on haul road based on their index from the staging cell backwards.
        # Spacing of 5 cells (10 meters) ensures they have physical separation at spawn.
        num_trucks = len(config.get("trucks", []))
        idx = 0
        for i, t_cfg in enumerate(config.get("trucks", [])):
            if t_cfg["id"] == self.id:
                idx = i
                break
        
        staging_row, staging_col = self.staging_cell
        spacing_cells = 5
        spawn_col_staggered = max(0, staging_col - (num_trucks - 1 - idx) * spacing_cells)
        self.spawn_cell: Tuple[int,int] = (spawn_row, spawn_col_staggered)

        # Exit cell (end of exit road)
        er_end              = config["dump_polygon"].get("exit_road", {"end": [118, 8]})["end"]
        self.exit_road_end: Tuple[int,int] = (int(er_end[1] / cell_size), int(er_end[0] / cell_size))

        # Exit corridor start (in polygon, where BFS target is)
        ec_start            = config["dump_polygon"]["exit_corridor"]["start"]
        self.exit_target: Tuple[int,int] = (int(ec_start[1] / cell_size), int(ec_start[0] / cell_size))

        # State
        self.state          = "HAUL_ROAD"
        self.cell           = self.spawn_cell
        self.prev_cell      = None
        self.target         = None
        self.approach_path: List[Tuple[int,int]] = []
        self.exit_path:     List[Tuple[int,int]] = []
        self.steps_in_state = 0
        self.dumps_completed= 0
        self.conflict_count = 0
        self.retry_wait     = 0  # steps to wait before retrying
        self.blocked_steps  = 0
        self.last_moved_cell = self.spawn_cell

        # Check if PileNet model is present
        self.pilenet_model_present = self._check_pilenet_model()

        self._lock = threading.Lock()
        print(f"[{self.id}] Agent initialised at {self.spawn_cell} "
              f"[{self.truck_class.upper()}: {self.payload}t, {self.width_m}m×{self.length_m}m]")
        # Report initial position immediately to register the truck on startup
        try:
            self._report_position()
        except Exception as e:
            print(f"[{self.id}] Failed to report initial position: {e}")

    # ── PileNet Model Check ──────────────────────────────────────────────────
    def _check_pilenet_model(self) -> bool:
        import os
        possible_paths = [
            os.path.join(os.path.dirname(__file__), "pilenet_model.pkl"),
            os.path.join(os.path.dirname(__file__), "pilenet_model.pth"),
            os.path.join(os.path.dirname(__file__), "..", "config", "pilenet_model.pkl"),
            os.path.join(os.path.dirname(__file__), "..", "config", "pilenet_model.pth"),
        ]
        model_path = None
        for p in possible_paths:
            if os.path.exists(p):
                model_path = p
                break
        if model_path:
            try:
                import torch
                from pilenet_model import PointNetClassifier
                self.pilenet_model = PointNetClassifier(num_classes=3, num_points=9)
                self.pilenet_model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
                self.pilenet_model.eval()
                return True
            except Exception as e:
                print(f"  [{self.id}] [PileNet] Failed to load PyTorch PointNet model: {e}")
                self.pilenet_model = None
                return False
        self.pilenet_model = None
        return False

    # ── HTTP helpers ───────────────────────────────────────────────────────────
    def _get_snapshot(self) -> Optional[dict]:
        """Pull full map snapshot from 8000. Retry with backoff."""
        for attempt in range(8):
            try:
                r = requests.get(f"{DUMPMAP_URL}/state", timeout=3)
                return r.json()
            except Exception as e:
                wait = 2 ** attempt
                print(f"[{self.id}] Snapshot fail (attempt {attempt+1}): {e}. Retry in {wait}s")
                time.sleep(wait)
        return None

    def _post(self, endpoint: str, data: dict) -> Optional[dict]:
        try:
            r = requests.post(f"{DUMPMAP_URL}/{endpoint}", json=data, timeout=3)
            return r.json()
        except Exception as e:
            print(f"[{self.id}] POST /{endpoint} failed: {e}")
            return None

    def _report_position(self, prev=None):
        """Report current cell to 8000 truck registry.
        Includes width_m + length_m (from Len) and target/path (from San).
        """
        active_path = []
        if self.state == "APPROACHING":
            active_path = list(self.approach_path)
        elif self.state == "EXITING":
            active_path = list(self.exit_path)
        elif self.state == "HAUL_ROAD":
            active_path = []

        self._post("truck_pos", {
            "id":              self.id,
            "cell":            list(self.cell),
            "prev_cell":       list(prev) if prev else None,
            "state":           self.state,
            "dumps_completed": self.dumps_completed,
            "region":          None,
            "color":           self.color,
            "width_m":         self.width_m,
            "length_m":        self.length_m,
            "backoff":         self.retry_wait,
            "target":          list(self.target) if self.target else None,
            "path":            [list(c) for c in active_path],
        })

    # ── PileNet (PointNet model inference integration) ─────────────────────────
    def _pilenet_scan_and_repath(self, path: List[Tuple[int,int]],
                                 target: Tuple[int,int],
                                 pile_threshold: float,
                                 snapshot: Optional[dict] = None) -> Optional[List[Tuple[int,int]]]:
        """
        PileNet: Scan 3 cells ahead on the current path.
        Uses the PyTorch PointNet model (if loaded) to classify local 3x3 point clouds
        centered around lookahead coordinates into FREE, TRUCK, or PILE.
        If an obstacle is classified, recalculates BFS path to target.
        """
        if not path:
            return path
        if snapshot is None:
            snapshot = self._get_snapshot()
        if not snapshot:
            return path

        trailing_limit = snapshot.get("trailing_limits", {}).get(self.id) if snapshot else None

        # Fast-path waiting on road segments:
        # If we are physically on a road segment and the first cell of our path exceeds trailing_limit, we stop and wait (no replanning)
        if self.cell[1] <= 10 or self.cell[1] >= 45:
            if trailing_limit is not None:
                if path and path[0][1] > trailing_limit:
                    print(f"  [{self.id}] Trailing limit block on road. Waiting...")
                    return None

        import numpy as np
        rows = snapshot["rows"]
        cols = snapshot["cols"]
        occupancy = np.array(snapshot["occupancy"], dtype=np.int8).reshape(rows, cols)
        height    = np.array(snapshot["height"],    dtype=np.float32).reshape(rows, cols)
        own_center = self.target

        def is_cell_own_dump(r, c):
            if self.target is None:
                return False
            tdr = r - self.target[0]
            tdc = c - self.target[1]
            # Use dump_radius + safety_margin to account for pile height bleed
            # beyond the mathematical dump radius
            return math.hypot(tdr, tdc) <= self.dump_radius + self.safety_margin

        # Build other truck positions and expand to their physical bounding boxes
        other_truck_cells = set()
        cell_size = snapshot.get("cell_size", 2.0)
        deadlock_escape = (self.blocked_steps >= 10)
        for t in snapshot.get("trucks", []):
            tid   = t.get("id")
            tcell = t.get("cell")
            if tid and tid != self.id and tcell:
                tr, tc = tcell
                # Do not expand footprint if in deadlock escape mode,
                # or on haul road (col <= 10), or on exit road (col >= 45)
                if 10 < tc < 45 and not deadlock_escape:
                    t_len = t.get("length_m", 12.0)
                    t_wid = t.get("width_m", 8.0)
                    half_len = int(math.ceil(t_len / 2.0 / cell_size))
                    half_wid = int(math.ceil(t_wid / 2.0 / cell_size))
                    # Add all cells within the physical footprint to other_truck_cells
                    for dr in range(-half_len, half_len + 1):
                        for dc in range(-half_wid, half_wid + 1):
                            other_truck_cells.add((tr + dr, tc + dc))
                else:
                    other_truck_cells.add((tr, tc))

        # Build other truck paths to avoid cutting in front of them
        other_truck_paths = set()
        for t in snapshot.get("trucks", []):
            tid = t.get("id")
            if tid != self.id:
                t_cell = t.get("cell")
                if t_cell:
                    path_cells = [tuple(c) for c in t.get("path", [])]
                    for cell in path_cells:
                        # Avoid cells inside the active polygon to prevent path crossings,
                        # but allow sharing road cells for queuing.
                        if 10 < cell[1] < 45:
                            if cell != self.cell and cell != target:
                                other_truck_paths.add(cell)
                        else:
                            idx = path_cells.index(cell)
                            if idx < 3:
                                if cell != self.cell and cell != target:
                                    other_truck_paths.add(cell)

        # Determine the safe distance in cells based on truck sizes to prevent collision
        # We want a safety buffer of at least 8.0 meters (4 cells) between their bumpers.
        safety_buffer_m = 8.0
        cell_size = snapshot.get("cell_size", 2.0)
        
        max_safe_cells = 3  # default lookahead for static obstacles (piles)
        for t in snapshot.get("trucks", []):
            tid = t.get("id")
            if tid == self.id:
                continue
            t_len = t.get("length_m", 12.0)
            d_safe = (self.length_m + t_len) / 2.0 + safety_buffer_m
            c_safe = int(math.ceil(d_safe / cell_size))
            if c_safe > max_safe_cells:
                max_safe_cells = c_safe

        collision = False
        lookahead = min(max_safe_cells, len(path))

        # Check safety margin of path cells against other piles
        LANE = 7
        HAUL_ROAD = 5
        EXIT_ROAD = 6
        for i in range(min(4, len(path))):
            pr, pc = path[i]
            p_occ = occupancy[pr, pc]

            is_own_dump = is_cell_own_dump(pr, pc)

            if not is_own_dump and p_occ not in (LANE, HAUL_ROAD, EXIT_ROAD):
                for dr in range(-self.safety_margin, self.safety_margin + 1):
                    for dc in range(-self.safety_margin, self.safety_margin + 1):
                        if dr*dr + dc*dc > self.safety_margin*self.safety_margin:
                            continue
                        r, c = pr + dr, pc + dc
                        if 0 <= r < rows and 0 <= c < cols:
                            if not is_cell_own_dump(r, c):
                                if occupancy[r, c] == 4 or height[r, c] >= 0.1:
                                    collision = True
                                    print(f"  [{self.id}] Lookahead Scan: Safety margin violation at ({pr}, {pc}) from pile at ({r}, {c})")
                                    break
                    if collision:
                        break
            if collision:
                break

        if not collision:
            # First, check path intersection and footprint overlap with other trucks
            for i in range(lookahead):
                nr, nc = path[i]
                if is_cell_own_dump(nr, nc):
                    continue

                if (nr, nc) in other_truck_paths:
                    collision = True
                    print(f"  [{self.id}] Path Scan: Intersecting other truck's path at ({nr}, {nc})")
                    break

                # Bounding footprint overlap check
                half_len_self = int(math.ceil(self.length_m / 2.0 / cell_size))
                half_wid_self = int(math.ceil(self.width_m / 2.0 / cell_size))
                footprint_overlap = False
                if 10 < nc < 45 and not deadlock_escape:
                    for dr in range(-half_len_self, half_len_self + 1):
                        for dc in range(-half_wid_self, half_wid_self + 1):
                            if (nr + dr, nc + dc) in other_truck_cells:
                                footprint_overlap = True
                                break
                        if footprint_overlap:
                            break
                else:
                    if (nr, nc) in other_truck_cells:
                        footprint_overlap = True

                if footprint_overlap:
                    collision = True
                    print(f"  [{self.id}] Footprint Scan: Overlapping other truck's footprint at ({nr}, {nc})")
                    break

        if not collision:
            if self.pilenet_model is not None:
                import torch
                for i in range(lookahead):
                    nr, nc = path[i]
                    if is_cell_own_dump(nr, nc):
                        continue
                    occ = occupancy[nr, nc]
                    if occ == 3: # BOUNDARY is an automatic collision
                        if i < 3: # Only close boundaries trigger collision
                            collision = True
                            print(f"  [{self.id}] PileNet (PointNet): Boundary obstacle detected at ({nr}, {nc})")
                            break
                        continue

                    # Optimization: Check if there's any non-zero height or occupied cells in the 3x3 window.
                    # If everything is flat ground, we know it's Class 0 (Free) without running the PyTorch model.
                    has_obstacle_candidate = False
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            r, c = nr + dr, nc + dc
                            if 0 <= r < rows and 0 <= c < cols:
                                if ((r, c) in other_truck_cells or occupancy[r, c] == 1) and (r, c) != self.cell:
                                    has_obstacle_candidate = True
                                    break
                                # For far-away scans (i >= 3), we only care about truck candidates, not piles
                                if i < 4 and (occupancy[r, c] == 4 or height[r, c] > 0.1):
                                    has_obstacle_candidate = True
                                    break
                        if has_obstacle_candidate:
                            break

                    if not has_obstacle_candidate:
                        continue  # Flat ground, skip PointNet inference

                    # Extract 3x3 local grid centered around (nr, nc) and map to a 3D point cloud
                    local_points = []
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            r, c = nr + dr, nc + dc
                            if 0 <= r < rows and 0 <= c < cols:
                                # Map truck occupancy to physical truck height (5m) for spatial point cloud representation
                                # Exclude self.cell to prevent detecting ourselves as an obstacle
                                if ((r, c) in other_truck_cells or occupancy[r, c] == 1) and (r, c) != self.cell:
                                    z = 5.0
                                else:
                                    z = float(height[r, c])
                            else:
                                z = 0.0
                            local_points.append([float(dr), float(dc), z])

                    # Shape (3, 9) transpose
                    pts_np = np.array(local_points, dtype=np.float32).T
                    # Convert to tensor and unsqueeze to add batch dimension -> shape (1, 3, 9)
                    pts_tensor = torch.from_numpy(pts_np).unsqueeze(0)

                    with torch.no_grad():
                        outputs = self.pilenet_model(pts_tensor)
                        _, predicted = outputs.max(1)
                        pred_class = predicted.item()

                    if pred_class == 1: # 1: TRUCK
                        collision = True
                        print(f"  [{self.id}] PileNet (PointNet): Truck obstacle classified at ({nr}, {nc})")
                        break
                    elif pred_class == 2 and i < 4: # 2: PILE (only close piles trigger collision)
                        collision = True
                        print(f"  [{self.id}] PileNet (PointNet): Pile obstacle classified at ({nr}, {nc})")
                        break
            else:
                # Fallback to rule-based scanning if PointNet not present/loaded
                 for i in range(lookahead):
                    nr, nc = path[i]
                    if is_cell_own_dump(nr, nc):
                        continue
                    occ = occupancy[nr, nc]
                    # Piles are only a collision if they are close (within index 4)
                    if i < 4 and (occ == 4 or height[nr, nc] >= pile_threshold):
                        collision = True
                        break
                    # Boundaries are a collision within full lookahead
                    if occ == 3:
                        collision = True
                        break

        if not collision:
            return path

        # If we are already at the exit target or on the exit road, we cannot repath (single lane).
        # We just wait (return None).
        if target == self.exit_target and (self.cell == self.exit_target or self.cell[0] == self.exit_target[0]):
            print(f"  [{self.id}] Obstacle detected on exit road. Waiting...")
            return None

        print(f"  [{self.id}] PileNet detected obstacle! Recalculating...")
        # Attempt a vehicle‑aware replanning using Hybrid A*
        # If Hybrid A* fails (returns empty), fall back to the classic BFS implementation.
        from spotiq import _bfs_path
        reserved_by = {
            (e[0], e[1]): e[2]
            for e in snapshot.get("reservations", [])
        }

        eff_safety_margin = 0 if deadlock_escape else self.safety_margin

        # Prepare a modified occupancy grid for Hybrid A* that includes other trucks and their paths
        grid_for_hybrid = occupancy.copy()
        for r, c in other_truck_cells:
            if 0 <= r < rows and 0 <= c < cols:
                grid_for_hybrid[r, c] = 1
        for r, c in other_truck_paths:
            if 0 <= r < rows and 0 <= c < cols:
                grid_for_hybrid[r, c] = 1
        for r in range(rows):
            for c in range(cols):
                if height[r, c] >= pile_threshold:
                    if not is_cell_own_dump(r, c):
                        grid_for_hybrid[r, c] = 4

        # First try Hybrid A* which respects the truck's turning radius.
        hybrid_path = hybrid_a_star(self.cell, target, grid_for_hybrid.tolist(), self.turning_radius,
                                    safety_margin=eff_safety_margin, trailing_limit=trailing_limit)
        new_path = None
        if hybrid_path:
            # Hybrid A* returns a list of (row, col) cells; ensure it respects reservations, positions, and paths of other trucks.
            valid = True
            for cell in hybrid_path:
                if cell == self.cell:
                    continue
                if reserved_by.get(cell) not in (None, self.id):
                    valid = False
                    break
                if cell in other_truck_cells:
                    valid = False
                    break
                if cell in other_truck_paths:
                    valid = False
                    break
            if valid:
                new_path = hybrid_path

        if new_path is None:
            # Fallback to BFS if Hybrid A* could not find a feasible path.
            for sm in range(eff_safety_margin, -1, -1):
                new_path = _bfs_path(self.cell, target, height, occupancy, rows, cols,
                                     reserved_by, self.id, other_trucks=other_truck_cells,
                                     pile_threshold=pile_threshold, allow_lane=True,
                                     own_dump_center=own_center, dump_radius=self.dump_radius,
                                     safety_margin=sm,
                                     other_truck_paths=other_truck_paths,
                                     trailing_limit=trailing_limit)
                if new_path is not None:
                    break

        if new_path is not None:
            print(f"  [{self.id}] PileNet found alternate route!")
            return [tuple(c) for c in new_path]
        else:
            print(f"  [{self.id}] PileNet: No alternate route, waiting.")
            return None

    def _has_path_conflict(self, snapshot: dict) -> bool:
        """
        Check if our planned path conflicts with another truck's path or position.
        We yield to exiting trucks or trucks with higher priority.
        Only checked when we and the other truck are both inside the polygon (10 < col < 45)
        to prevent deadlocks on the haul road and exit road queues.
        """
        # Only check conflicts if we are inside the polygon
        if not (10 < self.cell[1] < 45):
            return False

        active_path = self.exit_path if self.state == "EXITING" else self.approach_path
        if not active_path:
            return False

        # Priorities: APPROACHING > DUMPING > EXITING > HAUL_ROAD
        # For the same state, higher truck ID has priority (T01 > T02 > T03)
        def has_priority(my_state, other_state, my_id, other_id):
            state_priority = {"APPROACHING": 3, "DUMPING": 2, "EXITING": 1, "HAUL_ROAD": 0}
            p1 = state_priority.get(my_state, 0)
            p2 = state_priority.get(other_state, 0)
            if p1 != p2:
                return p1 > p2
            return my_id < other_id  # T01 has priority over T02

        my_path_set = set(active_path)

        for t in snapshot.get("trucks", []):
            oid = t.get("id")
            if oid == self.id:
                continue

            ostate = t.get("state")
            if ostate == "DONE":
                continue

            ocell = t.get("cell")
            if not ocell:
                continue

            otr, otc = ocell
            # Only check conflicts with trucks that are also inside the polygon
            if not (10 < otc < 45):
                continue

            # Check if this other truck has priority over us
            if has_priority(ostate, self.state, oid, self.id):
                # Other truck has priority! Check if its position or path conflicts with our path.
                opath = [tuple(c) for c in t.get("path", [])]

                # 1. Check if other truck's current cell is close to our path
                for idx_self, (pr, pc) in enumerate(active_path):
                    if math.sqrt((pr - otr)**2 + (pc - otc)**2) <= 6.0:
                        if opath:
                            # Estimate direction of travel for both trucks
                            dir_other = (opath[0][0] - otr, opath[0][1] - otc)
                            next_idx = min(len(active_path) - 1, idx_self + 1)
                            dir_self = (active_path[next_idx][0] - pr, active_path[next_idx][1] - pc)
                            dot = dir_self[0] * dir_other[0] + dir_self[1] * dir_other[1]
                            if dot > 0:
                                # Moving in the same direction, other truck is ahead and moving away.
                                # No need to yield, spacing checks will keep them separated.
                                continue
                        return True

                # 2. Check if other truck's planned path overlaps/conflicts with our path
                for idx_self, (pr, pc) in enumerate(active_path):
                    for idx_other, (opr, opc) in enumerate(opath):
                        if math.sqrt((pr - opr)**2 + (pc - opc)**2) <= 4.0:
                            # Estimate direction of travel at overlap cell
                            dir_self = (0, 0)
                            if idx_self < len(active_path) - 1:
                                dir_self = (active_path[idx_self+1][0] - pr, active_path[idx_self+1][1] - pc)
                            elif idx_self > 0:
                                dir_self = (pr - active_path[idx_self-1][0], pc - active_path[idx_self-1][1])

                            dir_other = (0, 0)
                            if idx_other < len(opath) - 1:
                                dir_other = (opath[idx_other+1][0] - opr, opath[idx_other+1][1] - opc)
                            elif idx_other > 0:
                                dir_other = (opr - opath[idx_other-1][0], opc - opath[idx_other-1][1])

                            dot = dir_self[0] * dir_other[0] + dir_self[1] * dir_other[1]

                            if dot > 0:
                                # Same direction: only yield if we are behind and very close
                                if idx_self >= idx_other and idx_self - idx_other <= 3:
                                    return True
                            else:
                                # Opposite/perpendicular direction: yield if we reach after or near the same time
                                if idx_self >= idx_other - 3:
                                    return True

        return False

    # ── Safe-distance check (from Deep — prevents haul-road collisions) ────────
    def _is_move_safe(self, next_cell: Tuple[int, int], snapshot: dict) -> bool:
        """
        Check if moving to next_cell is safe from colliding/overlapping with other trucks.
        Uses physical footprint footprint overlap inside the polygon (10 < col < 45) and
        standard queue distance checks on haul/exit roads.
        """
        cs = snapshot["cell_size"]
        nr, nc = next_cell
        nx, ny = (nc + 0.5) * cs, (nr + 0.5) * cs

        cr, cc = self.cell
        cx, cy = (cc + 0.5) * cs, (cr + 0.5) * cs

        # Trailing limit check on road segments:
        if cc <= 10 or cc >= 45:
            trailing_limit = snapshot.get("trailing_limits", {}).get(self.id)
            if trailing_limit is not None:
                # Safe if and only if next_cell does not cross trailing_limit (column > trailing_limit is unsafe)
                return nc <= trailing_limit
            return True

        for t in snapshot.get("trucks", []):
            tid = t.get("id")
            if tid == self.id:
                continue

            other_state = t.get("state")
            if other_state == "DONE":
                continue

            ocell = t.get("cell")
            if not ocell:
                continue

            orr, oc = ocell
            ox, oy = (oc + 0.5) * cs, (orr + 0.5) * cs

            other_cfg    = next((tc for tc in self.config["trucks"] if tc["id"] == tid), {})

            # If both trucks are EXITING, use relaxed proximity check (they are
            # heading in the same direction and should queue up, not deadlock)
            if self.state == "EXITING" and other_state == "EXITING":
                # Only block if next_cell is within 2 cells of the other truck
                if abs(nr - orr) <= 2 and abs(nc - oc) <= 2:
                    return False
                continue

            # If both trucks are inside the polygon (10 < col < 45), check physical footprint overlap (with sum of half-lengths/widths)
            if 10 < cc < 45 and 10 < oc < 45:
                # If deadlock escape, skip expanded footprint check and only check center cell proximity
                if self.blocked_steps >= 10:
                    if abs(nr - orr) <= 1 and abs(nc - oc) <= 1:
                        return False
                    continue

                half_len_self = int(math.ceil(self.length_m / 2.0 / cs))
                half_wid_self = int(math.ceil(self.width_m / 2.0 / cs))

                other_length = other_cfg.get("length_m", 12.0)
                other_width  = other_cfg.get("width_m", 8.0)
                half_len_other = int(math.ceil(other_length / 2.0 / cs))
                half_wid_other = int(math.ceil(other_width / 2.0 / cs))
                
                # Check if the footprints of the two trucks (with a 1-cell safety cushion) overlap
                max_r_diff = half_len_self + half_len_other + 1
                max_c_diff = half_wid_self + half_wid_other + 1
                if abs(nr - orr) <= max_r_diff and abs(nc - oc) <= max_c_diff:
                    return False
                continue

            # Standard queue distance safety on haul/exit roads (fallback if not both in polygon or on road segments together)
            other_length = other_cfg.get("length_m", 12.0)
            safe_dist    = (self.length_m + other_length) / 2.0 + 3.0

            curr_dist = math.sqrt((cx - ox)**2 + (cy - oy)**2)
            next_dist = math.sqrt((nx - ox)**2 + (ny - oy)**2)

            if next_dist < safe_dist and next_dist < curr_dist:
                return False

        return True

    # ── Main loop ──────────────────────────────────────────────────────────────
    def run_loop(self):
        """Runs forever in its own thread. One step per STEP_INTERVAL."""
        while True:
            try:
                self._step()
            except Exception as e:
                print(f"[{self.id}] Error in step: {e}")
            time.sleep(STEP_INTERVAL)

    def _step(self):
        self.steps_in_state += 1

        # Track blocked steps to resolve deadlocks
        if self.cell == getattr(self, "last_moved_cell", None):
            self.blocked_steps += 1
        else:
            self.last_moved_cell = self.cell
            self.blocked_steps = 0

        # ── Backoff countdown ──────────────────────────────────────────────
        if self.retry_wait > 0:
            self.retry_wait -= 1
            return

        # ── HAUL_ROAD: check PileNet, query map, assign non-colliding spot, route directly ──
        if self.state == "HAUL_ROAD":
            # 2. Get snapshot
            snapshot = self._get_snapshot()
            if snapshot is None:
                return

            # 3. Call SpotIQ to assign target, path starting from spawn cell (self.cell)
            result = assign_target(
                self.id, self.cell, snapshot, self.config
            )
            if result is None:
                print(f"  [{self.id}] No target spot assigned by SpotIQ - waiting at entry point")
                self.retry_wait = 3
                return

            target_cell   = tuple(result["target_cell"])
            approach_path = [tuple(c) for c in result["approach_path"]]

            # 4. Attempt atomic reservation on 8000
            resp = self._post("reserve", {
                "truck_id":    self.id,
                "target_cell": list(target_cell),
            })
            if resp and resp.get("success"):
                self.target         = target_cell
                self.approach_path  = approach_path
                self.state          = "APPROACHING"
                self.steps_in_state = 0
                print(f"  [{self.id}] Reserved spot {target_cell} directly from entry point - APPROACHING")
                self._report_position()
            else:
                wait = 3 * (self.conflict_count + 1)
                self.conflict_count += 1
                self.retry_wait = wait
                print(f"  [{self.id}] Reservation conflict for {target_cell} - waiting at entry point (backoff {wait} steps)")

        # ── APPROACHING: move one step along path (with PileNet) ───────────
        elif self.state == "APPROACHING":
            # Safety check: verify target is not colliding with existing piles in DumpLog
            if not self._verify_target_safety_with_dumplog():
                print(f"  [{self.id}] Target {self.target} is no longer safe (collides with existing pile)! Recalculating new target...")
                self._post("release", {"truck_id": self.id})
                self.target         = None
                self.approach_path  = []
                self.state          = "HAUL_ROAD"
                self.steps_in_state = 0
                self._report_position()
                return

            if not self.approach_path:
                # Arrived at target
                self.state          = "DUMPING"
                self.steps_in_state = 0
                print(f"  [{self.id}] Arrived at {self.cell} - DUMPING")
                self._report_position()
                return

            # Traffic coordination: check path conflicts (ignored if blocked to resolve deadlocks)
            snapshot = self._get_snapshot()
            if snapshot and self.blocked_steps < 10 and self._has_path_conflict(snapshot):
                # Try to back up to clear conflict
                next_cell = self.approach_path[0]
                dir_forward = (next_cell[0] - self.cell[0], next_cell[1] - self.cell[1])
                backward_cell = (self.cell[0] - dir_forward[0], self.cell[1] - dir_forward[1])
                
                rows = snapshot["rows"]
                cols = snapshot["cols"]
                import numpy as np
                occupancy = np.array(snapshot["occupancy"]).reshape(rows, cols)
                height = np.array(snapshot["height"]).reshape(rows, cols)
                
                br, bc = backward_cell
                if 0 <= br < rows and 0 <= bc < cols and occupancy[br, bc] in (0, 7, 5, 6) and height[br, bc] < 0.1:
                    if self._is_move_safe(backward_cell, snapshot):
                        prev = self.cell
                        self.approach_path.insert(0, prev)
                        self.cell = backward_cell
                        self.prev_cell = prev
                        self._report_position(prev)
                        print(f"  [{self.id}] Traffic Yield: Backing up to {self.cell} to clear path conflict.")
                        return
                
                print(f"  [{self.id}] Traffic Yield: Waiting because of path conflict with higher-priority truck.")
                return

            # PileNet: scan ahead and repath if blocked
            new_path = self._pilenet_scan_and_repath(
                self.approach_path, self.target, pile_threshold=0.1, snapshot=snapshot
            )
            if new_path is None:
                return  # waiting for path to clear
            self.approach_path = new_path

            # Safety check: verify moving to next cell is safe from colliding with other trucks
            if snapshot:
                next_cell = self.approach_path[0]
                if not self._is_move_safe(next_cell, snapshot):
                    print(f"  [{self.id}] Approach block - waiting for safe distance to {next_cell}")
                    return

            prev      = self.cell
            self.cell = self.approach_path.pop(0)
            self._report_position(prev)
            print(f"  [{self.id}] Approaching -> {self.cell}")

        # ── DUMPING: wait 3 steps, then apply dump ────────────────────────
        elif self.state == "DUMPING":
            if self.steps_in_state >= 3:
                resp = self._post("dump", {
                    "truck_id":       self.id,
                    "center_cell":    list(self.cell),
                    "payload_tonnes": self.payload,
                })
                if resp and resp.get("ok"):
                    self.dumps_completed += 1
                    dump_id = resp.get("dump_id", "?")
                    print(f"  [{self.id}] Dump complete #{self.dumps_completed} "
                          f"({dump_id}) at {self.cell}")

                    # Compute exit path using snapshot
                    self._rebuild_exit_path()

                    self.state          = "EXITING"
                    self.steps_in_state = 0
                    self.conflict_count = 0
                    self._report_position()

        # ── EXITING: move toward exit road (with PileNet) ─────────────────
        elif self.state == "EXITING":
            if not self.exit_path:
                # Reached exit — clear occupancy and reset
                self._post("truck_clear", {
                    "id": self.id, "cell": list(self.cell), "state": "DONE"
                })
                self.state          = "DONE"
                self.steps_in_state = 0
                print(f"  [{self.id}] Exited polygon")
                return

            # Traffic coordination: check path conflicts (ignored if blocked to resolve deadlocks)
            snapshot = self._get_snapshot()
            if snapshot and self.blocked_steps < 10 and self._has_path_conflict(snapshot):
                # Try to back up to clear conflict
                next_cell = self.exit_path[0]
                dir_forward = (next_cell[0] - self.cell[0], next_cell[1] - self.cell[1])
                backward_cell = (self.cell[0] - dir_forward[0], self.cell[1] - dir_forward[1])
                
                rows = snapshot["rows"]
                cols = snapshot["cols"]
                import numpy as np
                occupancy = np.array(snapshot["occupancy"]).reshape(rows, cols)
                height = np.array(snapshot["height"]).reshape(rows, cols)
                
                br, bc = backward_cell
                if 0 <= br < rows and 0 <= bc < cols and occupancy[br, bc] in (0, 7, 5, 6) and height[br, bc] < 0.1:
                    if self._is_move_safe(backward_cell, snapshot):
                        prev = self.cell
                        self.exit_path.insert(0, prev)
                        self.cell = backward_cell
                        self.prev_cell = prev
                        self._report_position(prev)
                        print(f"  [{self.id}] Traffic Yield: Backing up to {self.cell} to clear path conflict.")
                        return
                
                print(f"  [{self.id}] Traffic Yield: Waiting because of path conflict with higher-priority truck.")
                return

            # PileNet: scan ahead and repath if blocked
            new_path = self._pilenet_scan_and_repath(
                self.exit_path, self.exit_target, pile_threshold=2.0, snapshot=snapshot
            )
            if new_path is None:
                return  # waiting
            if new_path is not self.exit_path:
                self.exit_path = new_path
                if snapshot:
                    self.exit_path += self._exit_road_cells(snapshot)

            # Safety check: verify moving to next cell is safe from colliding with other trucks
            if snapshot:
                next_cell = self.exit_path[0]
                if not self._is_move_safe(next_cell, snapshot):
                    print(f"  [{self.id}] Exit block - waiting for safe distance to {next_cell}")
                    return

            prev      = self.cell
            self.cell = self.exit_path.pop(0)
            self._report_position(prev)
            print(f"  [{self.id}] Exiting -> {self.cell}")

        # ── DONE: reset for next cycle ────────────────────────────────────
        elif self.state == "DONE":
            self._reset()

    def _exit_road_cells(self, snapshot: dict) -> List[Tuple[int,int]]:
        """Build exit road cell list from config."""
        er = self.config["dump_polygon"].get("exit_road", {})
        if not er:
            return []
        cs  = snapshot["cell_size"]
        sx, sy = er["start"]
        ex, ey = er["end"]
        r_road = int(sy / cs)
        c_s    = int(sx / cs)
        c_e    = int(ex / cs)
        step   = 1 if c_e >= c_s else -1
        return [(r_road, c) for c in range(c_s, c_e + step, step)]

    def _reset(self):
        """Reset to HAUL_ROAD for next cycle."""
        snapshot = self._get_snapshot()
        if snapshot:
            sr, sc = self.spawn_cell
            for t in snapshot.get("trucks", []):
                if t.get("id") == self.id:
                    continue
                tcell = t.get("cell")
                if tcell:
                    tr, tc = tcell
                    # If other truck is close to our spawn cell, defer reset
                    if abs(tr - sr) <= 1 and abs(tc - sc) <= 4:
                        print(f"  [{self.id}] Spawn cell {self.spawn_cell} blocked by {t.get('id')} at {tcell}. Deferring reset.")
                        return

        self.state          = "HAUL_ROAD"
        self.cell           = self.spawn_cell
        self.prev_cell      = None
        self.target         = None
        self.approach_path  = []
        self.exit_path      = []
        self.steps_in_state = 0
        self.retry_wait     = 0
        self.conflict_count = 0
        self._report_position()
        print(f"  [{self.id}] Reset -> HAUL_ROAD")

    def _rebuild_exit_path(self):
        """Query latest map snapshot and build exit path back to the exit road."""
        snapshot = self._get_snapshot()
        if snapshot:
            from spotiq import _bfs_path
            from hybrid_a_star import hybrid_a_star
            import numpy as np
            rows = snapshot["rows"]
            cols = snapshot["cols"]
            height    = np.array(snapshot["height"],    dtype=np.float32).reshape(rows, cols)
            occupancy = np.array(snapshot["occupancy"], dtype=np.int8).reshape(rows, cols)
            reserved_by_exit = {
                (e[0], e[1]): e[2]
                for e in snapshot.get("reservations", [])
            }
            trailing_limit = snapshot.get("trailing_limits", {}).get(self.id)
            
            # Build other truck positions and paths
            other_truck_cells = set()
            other_truck_paths = set()
            cell_size = snapshot.get("cell_size", 2.0)
            for t in snapshot.get("trucks", []):
                tid = t.get("id")
                if tid != self.id:
                    t_cell = t.get("cell")
                    if t_cell:
                        tr, tc = t_cell
                        # Footprint expansion inside the polygon
                        if 10 < tc < 45:
                            t_len = t.get("length_m", 12.0)
                            t_wid = t.get("width_m", 8.0)
                            half_len = int(math.ceil(t_len / 2.0 / cell_size))
                            half_wid = int(math.ceil(t_wid / 2.0 / cell_size))
                            for dr in range(-half_len, half_len + 1):
                                for dc in range(-half_wid, half_wid + 1):
                                    other_truck_cells.add((tr + dr, tc + dc))
                        else:
                            other_truck_cells.add((tr, tc))

                        path_cells = [tuple(c) for c in t.get("path", [])]
                        for cell in path_cells:
                            # Avoid cells inside the active polygon to prevent path crossings,
                            # but allow sharing road cells for queuing.
                            if 10 < cell[1] < 45:
                                if cell != self.cell and cell != self.exit_target:
                                    other_truck_paths.add(cell)
                            else:
                                idx = path_cells.index(cell)
                                if idx < 3:
                                    if cell != self.cell and cell != self.exit_target:
                                        other_truck_paths.add(cell)

            # Enforce turning radius by driving straight forward first
            cell_size = snapshot.get("cell_size", 2.0)
            req_cells = int(math.ceil(self.turning_radius / cell_size))
            
            # Find the best cardinal direction that is clear
            best_dir = None
            max_clear = 0
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                clear_count = 0
                for step in range(1, req_cells + 1):
                    nr = self.cell[0] + dr * step
                    nc = self.cell[1] + dc * step
                    if 0 <= nr < rows and 0 <= nc < cols:
                        # Allow our own dump footprint cells to be traversed
                        is_own_dump = False
                        if self.target is not None:
                            tdr = nr - self.target[0]
                            tdc = nc - self.target[1]
                            if math.sqrt(tdr**2 + tdc**2) <= self.dump_radius + self.safety_margin:
                                is_own_dump = True
                        
                        occ = occupancy[nr, nc]
                        if not is_own_dump and (occ in (3, 1, 4) or height[nr, nc] >= 0.1):
                            break
                        clear_count += 1
                    else:
                        break
                if clear_count > max_clear:
                    max_clear = clear_count
                    best_dir = (dr, dc)

            straight_path = []
            start_cell = self.cell
            if best_dir and max_clear > 0:
                dr, dc = best_dir
                for step in range(1, max_clear + 1):
                    straight_path.append((self.cell[0] + dr * step, self.cell[1] + dc * step))
                start_cell = straight_path[-1]

            path = None
            for sm in range(self.safety_margin, -1, -1):
                path = _bfs_path(start_cell, self.exit_target,
                                 height, occupancy, rows, cols,
                                 reserved_by=reserved_by_exit,
                                 truck_id=self.id,
                                 other_trucks=other_truck_cells,
                                 pile_threshold=2.0,
                                 allow_lane=True,
                                 own_dump_center=self.target,
                                 dump_radius=self.dump_radius,
                                 safety_margin=sm,
                                 other_truck_paths=other_truck_paths,
                                 trailing_limit=trailing_limit)
                if path is not None:
                    break

            if path is None:
                # Fallback to direct BFS from current cell if path from straight_end is blocked
                for sm in range(self.safety_margin, -1, -1):
                    path = _bfs_path(self.cell, self.exit_target,
                                     height, occupancy, rows, cols,
                                     reserved_by=reserved_by_exit,
                                     truck_id=self.id,
                                     other_trucks=other_truck_cells,
                                     pile_threshold=2.0,
                                     allow_lane=True,
                                     own_dump_center=self.target,
                                     dump_radius=self.dump_radius,
                                     safety_margin=sm,
                                     other_truck_paths=other_truck_paths,
                                     trailing_limit=trailing_limit)
                    if path is not None:
                        break
                if path is None:
                    print(f"  [{self.id}] Trapped! Unable to find exit route.")
                    self.exit_path = []
                else:
                    self.exit_path = [tuple(c) for c in path]
                    self.exit_path += self._exit_road_cells(snapshot)
            else:
                self.exit_path = straight_path + [tuple(c) for c in path]
                self.exit_path += self._exit_road_cells(snapshot)
        else:
            self.exit_path = []

    def _verify_target_safety_with_dumplog(self) -> bool:
        """
        Verify target is not too close to any previously recorded dumps in the SQLite DumpLog.
        Safe distance threshold = 2 * dump_radius cells.
        """
        if not self.target:
            return True
        try:
            r = requests.get(f"{DUMPMAP_URL}/dumps", timeout=2)
            if r.status_code == 200:
                data = r.json()
                dumps = data.get("dumps", [])
                tr, tc = self.target

                sim_cfg     = self.config.get("simulation", {})
                dump_radius = sim_cfg.get("dump_radius_cells", 3)
                min_safe_dist = 2 * dump_radius  # 6 cells (12m)

                for d in dumps:
                    dr = d.get("center_row")
                    dc = d.get("center_col")
                    if dr is None or dc is None:
                        continue

                    # Euclidean distance in grid cells
                    dist = math.sqrt((tr - dr)**2 + (tc - dc)**2)
                    if dist < min_safe_dist:
                        print(f"  [{self.id}] Target safety violation: target {self.target} is only {dist:.2f} cells "
                              f"from existing dump {d['dump_id']} at ({dr}, {dc}) (safe threshold: {min_safe_dist})")
                        return False
            return True
        except Exception as e:
            print(f"  [{self.id}] Error in target safety validation: {e}")
            return True

    def status(self) -> dict:
        return {
            "id":              self.id,
            "state":           self.state,
            "cell":            list(self.cell),
            "dumps_completed": self.dumps_completed,
            "retry_wait":      self.retry_wait,
            "conflict_count":  self.conflict_count,
            "payload_tonnes":  self.payload,
            "width_m":         self.width_m,
            "length_m":        self.length_m,
            "class":           self.truck_class,
        }
