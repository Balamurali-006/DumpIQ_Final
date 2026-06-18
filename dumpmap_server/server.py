"""
server.py — DumpIQ V2 DumpMap Server (Port 8000)  [FastAPI + uvicorn]
======================================================================
State authority for the entire simulation.
Merged from:
  - Deep  : base geometry, SafeZone, SpotIQ-lane dumpmap
  - Len   : FastAPI + uvicorn, SQLite DumpLog DB, /dumps endpoints
  - San   : (no dumpmap_server changes needed — SpotIQ is in truck_agent_server)

REST API:
  GET  /ping          → health check
  GET  /state         → full snapshot (for truck agents + browser)
  POST /reserve       → atomic reservation (threading.Lock protected)
  POST /release       → free a truck's reservation
  POST /dump          → apply material dump to height map + log to DB
  POST /truck_pos     → update truck position in registry
  POST /truck_clear   → clear truck occupancy from grid
  GET  /dumps         → all dump records (newest first)
  GET  /dumps/{id}    → single dump record
  GET  /docs          → FastAPI auto-generated OpenAPI docs

SocketIO:
  emit 'state' → full state broadcast to browser at 10Hz
"""

import asyncio
import json
import math
import os
import sys
import threading
from contextlib import asynccontextmanager
from typing import Optional, Any

import socketio
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add parent dir so we can load config / sibling modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dumpmap  import DumpMap, BOUNDARY, FREE, OCCUPIED, RESERVED, HAUL_ROAD, EXIT_ROAD
from safezone import SafeZone, SafetyStatus
import db as dump_db

# ── Load config ───────────────────────────────────────────────────────────────
_cfg_path = os.path.join(os.path.dirname(__file__), "..", "config", "dump_config.json")
with open(_cfg_path) as f:
    CONFIG = json.load(f)

# ── Core state ────────────────────────────────────────────────────────────────
dumpmap  = DumpMap(CONFIG)
safezone = SafeZone(dumpmap, CONFIG)
dump_db.init_db()

# Truck registry: truck_id → {id, cell, state, dumps_completed, region, color, backoff}
truck_registry: dict = {}

# ── Threading lock for atomic reservation (state is mutated from async + threads)
_state_lock = threading.Lock()

# ── SocketIO (python-socketio AsyncServer in ASGI mode) ──────────────────────
sio = socketio.AsyncServer(
    async_mode="asgi",
    cors_allowed_origins="*",
)

# ── Pydantic request models ───────────────────────────────────────────────────
class ReserveBody(BaseModel):
    truck_id:    str
    target_cell: list[int]   # [row, col]


class ReleaseBody(BaseModel):
    truck_id: str


class DumpBody(BaseModel):
    truck_id:       str
    center_cell:    list[int]  # [row, col]
    payload_tonnes: float


class TruckPosBody(BaseModel):
    model_config = {"extra": "allow"}   # pass unknown fields through to registry
    id:               str
    cell:             list[int]
    prev_cell:        Optional[list[int]] = None
    state:            str
    dumps_completed:  int              = 0
    region:           Optional[str]    = None
    color:            Optional[list[int]] = None   # [R, G, B] 0-255
    width_m:          Optional[float]  = None
    length_m:         Optional[float]  = None
    backoff:          int              = 0


class TruckClearBody(BaseModel):
    id:    str
    cell:  list[int]
    state: str = "DONE"


# ── Helpers ───────────────────────────────────────────────────────────────────
def _get_dump_cells(target_cell: tuple) -> list:
    """Return all cells in dump radius + 1 buffer around target."""
    tr, tc = target_cell
    dump_radius = dumpmap.dump_radius + 1
    cells = []
    for r in range(max(0, tr - dump_radius), min(dumpmap.rows, tr + dump_radius + 1)):
        for c in range(max(0, tc - dump_radius), min(dumpmap.cols, tc + dump_radius + 1)):
            if math.sqrt((r - tr)**2 + (c - tc)**2) <= dump_radius:
                if dumpmap.occupancy[r, c] != BOUNDARY:
                    cells.append((r, c))
    return cells


def get_trailing_limit(truck_id: str, road_segment: str) -> Optional[int]:
    """
    For a given truck on a given road segment (haul road: col <= 10, exit road: col >= 45),
    find every other truck currently on that same road segment that is ahead of it in the direction of travel.
    Among those, find the one whose rear bumper is closest to it (i.e. lead truck with minimum column).
    Return the column at which this truck's own path must stop:
    that lead truck's position, minus its own half-length, minus the following truck's half-length, minus the configured safety margin.
    Return None if no truck ahead exists on that segment.
    """
    self_truck = truck_registry.get(truck_id)
    if not self_truck:
        return None
    
    self_cell = self_truck.get("cell")
    if not self_cell or len(self_cell) != 2:
        return None
    self_r, self_c = self_cell

    cell_size = CONFIG["grid"]["cell_size"]

    # Filter other trucks on the same road segment
    ahead_trucks = []
    for other_id, other_truck in truck_registry.items():
        if other_id == truck_id:
            continue
        
        other_cell = other_truck.get("cell")
        if not other_cell or len(other_cell) != 2:
            continue
        other_r, other_c = other_cell

        if road_segment == "haul":
            # Haul road cells have column <= 10
            # Direction of travel is left-to-right (increasing columns)
            # Both self and other must be on haul road segment
            if self_c <= 10 and other_c <= 10 and other_c > self_c:
                ahead_trucks.append(other_truck)
        elif road_segment == "exit":
            # Exit road cells have column >= 45
            # Direction of travel is left-to-right (increasing columns)
            # Both self and other must be on exit road segment
            if self_c >= 45 and other_c >= 45 and other_c > self_c:
                ahead_trucks.append(other_truck)

    if not ahead_trucks:
        return None

    # Find the lead truck closest to us (i.e. the one with the smallest column index)
    # Since direction of travel is increasing columns, the lead truck closest to us is the one with min column.
    lead_truck = min(ahead_trucks, key=lambda t: t["cell"][1])
    lead_c = lead_truck["cell"][1]

    # Get dimensions
    lead_len_m = lead_truck.get("length_m", 12.0)
    self_len_m = self_truck.get("length_m", 12.0)
    
    half_len_lead = int(math.ceil(lead_len_m / 2.0 / cell_size))
    half_len_self = int(math.ceil(self_len_m / 2.0 / cell_size))

    # Calculate configured safety margin of self (following truck)
    self_wid_m = self_truck.get("width_m", 8.0)
    raw_margin = math.ceil(self_wid_m / (3.0 * cell_size))
    self_safety_margin = max(1, min(3, int(raw_margin)))

    # Compute trailing limit
    limit_col = lead_c - half_len_lead - half_len_self - self_safety_margin
    return limit_col


def _build_browser_state() -> dict:
    """Build full state dict for browser + agents."""
    snap = dumpmap.to_snapshot()
    snap["safezone"]        = safezone.to_list()
    snap["trucks"]          = list(truck_registry.values())
    snap["safezone_stats"]  = safezone.get_stats()
    snap["polygon_vertices"] = CONFIG["dump_polygon"]["vertices"]
    snap["haul_road"]       = CONFIG["dump_polygon"].get("haul_road")
    snap["exit_road"]       = CONFIG["dump_polygon"].get("exit_road")

    # Calculate trailing limits for all active trucks
    trailing_limits = {}
    for tid, truck in truck_registry.items():
        cell = truck.get("cell")
        limit = None
        if cell and len(cell) == 2:
            r, c = cell
            if c <= 10:
                limit = get_trailing_limit(tid, "haul")
            elif c >= 45:
                limit = get_trailing_limit(tid, "exit")
        trailing_limits[tid] = limit
    snap["trailing_limits"] = trailing_limits

    return snap


# ── Background broadcast loop (runs as asyncio Task) ──────────────────────────
async def _broadcast_loop():
    """Tick DumpMap state and push to browser at 10 Hz."""
    while True:
        with _state_lock:
            dumpmap.tick()
            safezone.tick()
            state = _build_browser_state()
        await sio.emit("state", state)
        await asyncio.sleep(0.1)


# ── FastAPI lifespan: start/stop background task ──────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_broadcast_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DumpIQ V2 — DumpMap Server",
    description="State authority for the dump simulation. Real-time broadcast via SocketIO.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST Endpoints ────────────────────────────────────────────────────────────

@app.get("/ping")
def ping():
    return {"ok": True, "step": dumpmap.step}


@app.get("/state")
def state():
    with _state_lock:
        data = _build_browser_state()
    return data


@app.post("/reserve")
def reserve(body: ReserveBody):
    """
    Atomic reservation. Lock ensures only one truck can check-and-commit at a time.
    """
    target_cell = tuple(body.target_cell)

    with _state_lock:
        cells   = _get_dump_cells(target_cell)
        success = dumpmap.reserve_region(body.truck_id, "RANDOM", cells)

    if success:
        print(f"  [8000/reserve] OK  - {body.truck_id} -> {target_cell}")
        return {"success": True}
    else:
        print(f"  [8000/reserve] FAIL - {body.truck_id} -> {target_cell} (conflict)")
        raise HTTPException(status_code=409, detail={"success": False, "reason": "conflict"})


@app.post("/release")
def release(body: ReleaseBody):
    """Release truck's reservation after dump or abort."""
    with _state_lock:
        dumpmap.release_reservation(body.truck_id)
    print(f"  [8000/release] {body.truck_id}")
    return {"ok": True}


@app.post("/dump")
def apply_dump(body: DumpBody):
    """
    Apply material dump to the height map and log to SQLite DB.
    """
    center   = tuple(body.center_cell)
    payload  = body.payload_tonnes
    truck_id = body.truck_id

    # Generate unique dump ID before acquiring state lock
    dump_id = dump_db.next_dump_id()

    with _state_lock:
        meta = dumpmap.apply_dump(center, payload, dump_id=dump_id, truck_id=truck_id)
        dumpmap.release_reservation(truck_id)
        current_step = dumpmap.step
        cell_size    = dumpmap.cell_size

    # Determine nearest region for this dump cell
    cr, cc   = center
    cx_m     = (cc + 0.5) * cell_size
    cy_m     = (cr + 0.5) * cell_size
    region   = None
    min_dist = float("inf")
    for reg in CONFIG.get("regions", []):
        rx, ry = reg["center"]
        dist = ((cx_m - rx)**2 + (cy_m - ry)**2) ** 0.5
        if dist < reg["radius"] and dist < min_dist:
            min_dist = dist
            region   = reg["id"]

    dump_db.record_dump(
        dump_id        = dump_id,
        truck_id       = truck_id,
        step           = current_step,
        center_row     = cr,
        center_col     = cc,
        center_x_m     = round(cx_m, 2),
        center_y_m     = round(cy_m, 2),
        payload_tonnes = payload,
        region         = region,
        height_before  = round(meta["height_before"], 3),
        height_after   = round(meta["height_after"],  3),
    )

    print(f"  [DB] Recorded {dump_id} ({truck_id}) at ({cr},{cc})")
    return {"ok": True, "dump_id": dump_id}


@app.post("/truck_pos")
def truck_pos(body: TruckPosBody):
    """
    Update truck position in the registry. Called by 8001 after every move.
    """
    tid = body.id
    with _state_lock:
        curr = tuple(body.cell)
        if body.prev_cell:
            dumpmap.set_truck_position(tid, tuple(body.prev_cell), curr)
        else:
            dumpmap.set_truck_position(tid, None, curr)
        truck_registry[tid] = body.model_dump()
    return {"ok": True}


@app.post("/truck_clear")
def truck_clear(body: TruckClearBody):
    """Clear a truck's occupancy from the grid (e.g. when exiting polygon)."""
    tid  = body.id
    cell = tuple(body.cell)
    with _state_lock:
        dumpmap.clear_truck_position(cell)
        if tid in truck_registry:
            truck_registry[tid]["state"] = body.state
    return {"ok": True}


@app.get("/dumps")
def get_dumps():
    """Return all dump records from the database (newest first)."""
    records = dump_db.get_all_dumps()
    return {"count": len(records), "dumps": records}


@app.get("/dumps/{dump_id}")
def get_dump(dump_id: str):
    """Return a single dump record by dump_id."""
    all_dumps = dump_db.get_all_dumps()
    record    = next((d for d in all_dumps if d["dump_id"] == dump_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail="not found")
    return record


# ── Combined ASGI app (FastAPI + SocketIO mounted at /) ───────────────────────
# python-socketio wraps the FastAPI app so SocketIO handshake (/socket.io/...)
# is handled transparently alongside all REST routes.
combined_app = socketio.ASGIApp(sio, other_asgi_app=app)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  DumpIQ V2 - DumpMap Server  [FastAPI + uvicorn]")
    print(f"  Grid: {dumpmap.cols}x{dumpmap.rows} cells  "
          f"({dumpmap.cols * dumpmap.cell_size}m x {dumpmap.rows * dumpmap.cell_size}m)")
    print(f"  Regions: {[r['id'] for r in dumpmap.regions]}")
    print(f"  Trucks:  {[t['id'] for t in CONFIG['trucks']]} "
          f"({[t['payload_tonnes'] for t in CONFIG['trucks']]}t)")
    print(f"  Listening on http://0.0.0.0:8000")
    print(f"  API Docs:   http://localhost:8000/docs")
    print("=" * 60)

    uvicorn.run(combined_app, host="0.0.0.0", port=8000, log_level="warning")
