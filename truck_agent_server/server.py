"""
server.py — DumpIQ V2 Truck Agent Server (Port 8001)  [FastAPI + uvicorn]
==========================================================================
Runs N independent truck agent threads.
Each truck pulls state from Port 8000, decides locally, posts back.

Merged from Len's FastAPI server with Deep's truck configs.

Endpoints:
  GET /ping    → health check
  GET /status  → current state of all trucks (debug)
  GET /docs    → FastAPI auto-generated OpenAPI docs
"""

import json
import os
import sys
import time
import threading
from contextlib import asynccontextmanager

import requests
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from truck_agent import TruckAgent

# ── Load config ───────────────────────────────────────────────────────────────
_cfg_path = os.path.join(os.path.dirname(__file__), "..", "config", "dump_config.json")
with open(_cfg_path) as f:
    CONFIG = json.load(f)

DUMPMAP_URL = "http://localhost:8000"

# ── Truck agents ──────────────────────────────────────────────────────────────
agents: list = []


# ── Wait for DumpMap server ───────────────────────────────────────────────────
def wait_for_dumpmap(max_wait: int = 30) -> bool:
    print("[8001] Waiting for DumpMap server on port 8000 ...")
    for _ in range(max_wait):
        try:
            r = requests.get(f"{DUMPMAP_URL}/ping", timeout=2)
            if r.json().get("ok"):
                print(f"[8001] DumpMap is up (step={r.json().get('step', 0)}). Starting trucks.")
                return True
        except Exception:
            pass
        time.sleep(1)
    print("[8001] ERROR: DumpMap server did not respond in time.")
    return False


def check_pilenet_model_present() -> bool:
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "pilenet_model.pkl"),
        os.path.join(os.path.dirname(__file__), "pilenet_model.pth"),
        os.path.join(os.path.dirname(__file__), "..", "config", "pilenet_model.pkl"),
        os.path.join(os.path.dirname(__file__), "..", "config", "pilenet_model.pth"),
    ]
    for p in possible_paths:
        if os.path.exists(p):
            return True
    return False


def _start_agents():
    """Called in a background thread so it doesn't block server startup."""
    if not wait_for_dumpmap():
        return

    model_present = check_pilenet_model_present()
    if model_present:
        print("[8001] [PileNet] PyTorch PointNet model is PRESENT.")
        try:
            import torch
            from pilenet_model import PointNetClassifier
            model = PointNetClassifier(num_classes=3, num_points=9)
            print(f"[8001] [PileNet] PointNet Architecture:\n{model}")
        except Exception as e:
            print(f"[8001] [PileNet] Failed to load model architecture for print: {e}")
    else:
        print("[8001] [PileNet] PyTorch PointNet model is NOT PRESENT (using simulated scanning fallback).")

    global agents
    for truck_cfg in CONFIG["trucks"]:
        agent = TruckAgent(truck_cfg, CONFIG)
        agents.append(agent)

    print(f"[8001] Starting {len(agents)} truck agent threads ...")
    for agent in agents:
        t = threading.Thread(target=agent.run_loop, daemon=True, name=agent.id)
        t.start()
        print(f"[8001] Thread started for {agent.id} "
              f"[{agent.truck_class.upper()}: {agent.payload}t]")
        time.sleep(0.5)


# ── Lifespan: kick off agent bootstrap thread ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_thread = threading.Thread(target=_start_agents, daemon=True, name="agent-init")
    init_thread.start()
    yield
    # Daemon threads will be cleaned up when the process exits


# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DumpIQ V2 — Truck Agent Server",
    description="Runs autonomous truck agents that interact with the DumpMap server.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST Endpoints ─────────────────────────────────────────────────────────────
@app.get("/ping")
def ping():
    return {"ok": True, "agents": len(agents)}


@app.get("/status")
def status():
    return {"agents": [a.status() for a in agents]}


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  DumpIQ V2 — Truck Agent Server  [FastAPI + uvicorn]")
    for t in CONFIG["trucks"]:
        print(f"    {t['id']}  [{t.get('class','?').upper()}]  "
              f"{t['payload_tonnes']}t  "
              f"{t['width_m']}m×{t['length_m']}m  "
              f"turn={t['turning_radius_m']}m")
    print(f"  DumpMap URL: {DUMPMAP_URL}")
    print(f"  Listening on http://0.0.0.0:8001")
    print(f"  API Docs:   http://localhost:8001/docs")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="warning")
