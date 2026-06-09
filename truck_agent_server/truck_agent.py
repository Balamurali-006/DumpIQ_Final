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

DUMPMAP_URL = "http://localhost:8000"

# How long each simulation step takes (seconds)
STEP_INTERVAL = 0.15


class TruckAgent:
    def __init__(self, cfg: dict, config: dict):
        self.id             = cfg["id"]
        self.payload        = cfg["payload_tonnes"]
        self.width_m        = cfg["width_m"]
        self.length_m       = cfg["length_m"]
        self.color          = cfg.get("color", [200, 200, 200])
        self.truck_class    = cfg.get("class", "unknown")
        self.config         = config

        # Grid params
        cell_size           = config["grid"]["cell_size"]
        hr_cfg              = config["dump_polygon"].get("haul_road", {"start": [0, 10]})
        sx, sy              = hr_cfg["start"]
        spawn_row           = int(sy / cell_size)
        spawn_col           = int(sx / cell_size)

        # Stagger trucks on haul road by their index
        idx                 = int(self.id[-1]) - 1   # T01→0, T02→1, T03→2
        self.spawn_cell: Tuple[int,int] = (spawn_row, spawn_col + idx)

        # Staging cell is end of haul road
        hr_end              = config["dump_polygon"].get("haul_road", {"end": [20, 10]})["end"]
        self.staging_cell: Tuple[int,int] = (int(hr_end[1] / cell_size), int(hr_end[0] / cell_size))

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

        # Check if PileNet model is present
        self.pilenet_model_present = self._check_pilenet_model()

        self._lock = threading.Lock()
        print(f"[{self.id}] Agent initialised at {self.spawn_cell} "
              f"[{self.truck_class.upper()}: {self.payload}t, {self.width_m}m×{self.length_m}m]")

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

        import numpy as np
        rows = snapshot["rows"]
        cols = snapshot["cols"]
        occupancy = np.array(snapshot["occupancy"], dtype=np.int8).reshape(rows, cols)
        height    = np.array(snapshot["height"],    dtype=np.float32).reshape(rows, cols)

        # Build other truck positions and expand to their physical bounding boxes
        other_truck_cells = set()
        cell_size = snapshot.get("cell_size", 2.0)
        for t in snapshot.get("trucks", []):
            tid   = t.get("id")
            tcell = t.get("cell")
            if tid and tid != self.id and tcell:
                tr, tc = tcell
                # Do not expand footprint on haul road (col <= 10) or exit road (col >= 45)
                # to prevent deadlocking queue at spawn and exit
                if 10 < tc < 45:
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

        if self.pilenet_model is not None:
            import torch
            for i in range(lookahead):
                nr, nc = path[i]
                if (nr, nc) in other_truck_cells:
                    collision = True
                    print(f"  [{self.id}] PileNet (PointNet): Truck obstacle detected at ({nr}, {nc}) (deterministic)")
                    break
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
                            if i < 3 and (occupancy[r, c] == 4 or height[r, c] > 0.1):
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
                elif pred_class == 2 and i < 3: # 2: PILE (only close piles trigger collision)
                    collision = True
                    print(f"  [{self.id}] PileNet (PointNet): Pile obstacle classified at ({nr}, {nc})")
                    break
        else:
            # Fallback to rule-based scanning if PointNet not present/loaded
            for i in range(lookahead):
                nr, nc = path[i]
                occ = occupancy[nr, nc]
                # Piles are only a collision if they are close (within index 3)
                if i < 3 and (occ == 4 or height[nr, nc] >= pile_threshold):
                    collision = True
                    break
                # Trucks or boundaries are a collision within full lookahead
                if occ in (1, 3) or (nr, nc) in other_truck_cells:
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
        from spotiq import _bfs_path
        reserved_by = {
            (e[0], e[1]): e[2]
            for e in snapshot.get("reservations", [])
        }

        new_path = _bfs_path(self.cell, target, height, occupancy, rows, cols,
                             reserved_by, self.id, other_trucks=other_truck_cells,
                             pile_threshold=pile_threshold, allow_lane=True)

        if new_path is not None:
            print(f"  [{self.id}] PileNet found alternate route!")
            return [tuple(c) for c in new_path]
        else:
            print(f"  [{self.id}] PileNet: No alternate route, waiting.")
            return None

    # ── Safe-distance check (from Deep — prevents haul-road collisions) ────────
    def _is_move_safe(self, next_cell: Tuple[int, int], snapshot: dict) -> bool:
        """
        Check if moving to next_cell is safe from colliding/overlapping with other trucks.
        Uses Euclidean distance and per-truck length-based safe separation.
        """
        cs = snapshot["cell_size"]
        nr, nc = next_cell
        nx, ny = (nc + 0.5) * cs, (nr + 0.5) * cs

        cr, cc = self.cell
        cx, cy = (cc + 0.5) * cs, (cr + 0.5) * cs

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

            # Safe distance = (length_A + length_B) / 2 + 3m buffer
            other_cfg    = next((tc for tc in self.config["trucks"] if tc["id"] == tid), {})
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

        # ── Backoff countdown ──────────────────────────────────────────────
        if self.retry_wait > 0:
            self.retry_wait -= 1
            return

        # ── HAUL_ROAD: check PileNet, query map, assign non-colliding spot, route directly ──
        if self.state == "HAUL_ROAD":
            # 1. Print PileNet check status
            self.pilenet_model_present = self._check_pilenet_model()
            if self.pilenet_model_present:
                print(f"  [{self.id}] PileNet model check: PRESENT")
            else:
                print(f"  [{self.id}] PileNet model check: NOT PRESENT (using fallback rule-based scanning)")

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

            # PileNet: scan ahead and repath if blocked
            snapshot = self._get_snapshot()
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

            # PileNet: scan ahead and repath if blocked
            snapshot = self._get_snapshot()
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
            import numpy as np
            rows = snapshot["rows"]
            cols = snapshot["cols"]
            height    = np.array(snapshot["height"],    dtype=np.float32).reshape(rows, cols)
            occupancy = np.array(snapshot["occupancy"], dtype=np.int8).reshape(rows, cols)
            reserved_by_exit = {
                (e[0], e[1]): e[2]
                for e in snapshot.get("reservations", [])
            }
            path = _bfs_path(self.cell, self.exit_target,
                             height, occupancy, rows, cols,
                             reserved_by=reserved_by_exit,
                             truck_id=self.id,
                             pile_threshold=2.0,
                             allow_lane=True)
            if path is None:
                print(f"  [{self.id}] Trapped! Unable to find exit route.")
                self.exit_path = []
            else:
                self.exit_path = [tuple(c) for c in path]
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
