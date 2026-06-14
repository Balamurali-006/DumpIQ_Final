"""
safezone.py — DumpIQ V2 Surface Stability Checker
==================================================
Three independent checks: age, slope, load.
Runs on Port 8000, reads from DumpMap.
"""

import numpy as np
from enum import Enum
from typing import Tuple, Dict
from dumpmap import DumpMap, BOUNDARY, HAUL_ROAD, EXIT_ROAD


class SafetyStatus(Enum):
    SAFE      = "SAFE"
    COOLING   = "COOLING"
    TOO_STEEP = "TOO_STEEP"
    OVERLOAD  = "OVERLOAD"
    BOUNDARY  = "BOUNDARY"


class SafeZone:
    def __init__(self, dumpmap: DumpMap, config: dict):
        self.dm = dumpmap
        sz_cfg = config.get("safezone", {})
        self.cooldown_steps    = sz_cfg.get("cooldown_steps",    20)
        self.max_slope_degrees = sz_cfg.get("max_slope_degrees", 25.0)
        self.max_pile_height   = sz_cfg.get("max_pile_height",   18.0)
        self._status_cache: Dict[Tuple[int,int], SafetyStatus] = {}
        self._cache_step = -1

    def is_safe(self, cell: Tuple[int,int]) -> bool:
        return self.check_cell(cell) == SafetyStatus.SAFE

    def check_cell(self, cell: Tuple[int,int]) -> SafetyStatus:
        r, c = cell
        dm = self.dm
        if dm.occupancy[r, c] in (BOUNDARY, HAUL_ROAD, EXIT_ROAD):
            return SafetyStatus.BOUNDARY
        if dm.cell_age[r, c] < self.cooldown_steps:
            return SafetyStatus.COOLING
        if self._compute_slope(r, c) > self.max_slope_degrees:
            return SafetyStatus.TOO_STEEP
        if dm.height[r, c] >= self.max_pile_height:
            return SafetyStatus.OVERLOAD
        return SafetyStatus.SAFE

    def scan_full_map(self) -> Dict[Tuple[int,int], SafetyStatus]:
        dm = self.dm
        rows, cols = dm.rows, dm.cols

        # 1. Identify valid and boundary cells
        is_boundary = np.isin(dm.occupancy, [BOUNDARY, HAUL_ROAD, EXIT_ROAD])

        # 2. Get heights and compute max neighbor height difference
        heights = dm.height
        max_diff = np.zeros((rows, cols), dtype=np.float32)

        # Shift in 4 directions to get neighbor differences, ignoring neighbors that are boundary/road
        if rows > 1:
            # Up neighbor
            diff_up = np.abs(heights[1:, :] - heights[:-1, :])
            valid_up = ~is_boundary[:-1, :]
            max_diff[1:, :] = np.where(valid_up, np.maximum(max_diff[1:, :], diff_up), max_diff[1:, :])

            # Down neighbor
            diff_down = np.abs(heights[:-1, :] - heights[1:, :])
            valid_down = ~is_boundary[1:, :]
            max_diff[:-1, :] = np.where(valid_down, np.maximum(max_diff[:-1, :], diff_down), max_diff[:-1, :])

        if cols > 1:
            # Left neighbor
            diff_left = np.abs(heights[:, 1:] - heights[:, :-1])
            valid_left = ~is_boundary[:, :-1]
            max_diff[:, 1:] = np.where(valid_left, np.maximum(max_diff[:, 1:], diff_left), max_diff[:, 1:])

            # Right neighbor
            diff_right = np.abs(heights[:, :-1] - heights[:, 1:])
            valid_right = ~is_boundary[:, 1:]
            max_diff[:, :-1] = np.where(valid_right, np.maximum(max_diff[:, :-1], diff_right), max_diff[:, :-1])

        # Compute slope in degrees
        slope_deg = np.degrees(np.arctan2(max_diff, dm.cell_size))

        # 3. Determine safety status for each non-boundary cell
        result = {}
        non_boundary_indices = np.argwhere(~is_boundary)

        ages = dm.cell_age
        cooldown = self.cooldown_steps
        max_slope = self.max_slope_degrees
        max_height = self.max_pile_height

        for r, c in non_boundary_indices:
            # Cast numpy.int64 → plain int so FastAPI JSON encoder can serialize the keys
            ri, ci = int(r), int(c)
            if ages[ri, ci] < cooldown:
                result[(ri, ci)] = SafetyStatus.COOLING
            elif slope_deg[ri, ci] > max_slope:
                result[(ri, ci)] = SafetyStatus.TOO_STEEP
            elif heights[ri, ci] >= max_height:
                result[(ri, ci)] = SafetyStatus.OVERLOAD
            else:
                result[(ri, ci)] = SafetyStatus.SAFE

        self._status_cache = result
        self._cache_step   = dm.step
        return result

    def get_cached_status(self, cell: Tuple[int,int]) -> SafetyStatus:
        if self._cache_step != self.dm.step:
            self.scan_full_map()
        return self._status_cache.get(cell, SafetyStatus.SAFE)

    def _compute_slope(self, r: int, c: int) -> float:
        dm        = self.dm
        h_center  = dm.height[r, c]
        max_diff  = 0.0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < dm.rows and 0 <= nc < dm.cols:
                if dm.occupancy[nr, nc] not in (BOUNDARY, HAUL_ROAD, EXIT_ROAD):
                    diff = abs(dm.height[nr, nc] - h_center)
                    max_diff = max(max_diff, diff)
        slope_rad = np.arctan2(max_diff, dm.cell_size)
        return float(np.degrees(slope_rad))

    def get_stats(self) -> dict:
        if self._cache_step != self.dm.step:
            self.scan_full_map()
        counts = {s: 0 for s in SafetyStatus}
        for status in self._status_cache.values():
            counts[status] += 1
        total = sum(counts[s] for s in SafetyStatus if s != SafetyStatus.BOUNDARY)
        return {
            "safe":      counts[SafetyStatus.SAFE],
            "cooling":   counts[SafetyStatus.COOLING],
            "too_steep": counts[SafetyStatus.TOO_STEEP],
            "overload":  counts[SafetyStatus.OVERLOAD],
            "total":     total,
            "safe_pct":  round(100.0 * counts[SafetyStatus.SAFE] / max(1, total), 1),
        }

    def tick(self):
        self.scan_full_map()

    def to_list(self):
        """Serialise non-safe cells for browser/agent snapshots."""
        return [
            [r, c, status.value]
            for (r, c), status in self._status_cache.items()
            if status not in (SafetyStatus.SAFE, SafetyStatus.BOUNDARY)
        ]
