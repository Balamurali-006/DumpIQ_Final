# DumpIQ V2 - Complete Project Context & Architecture

**DumpIQ V2** is a real-time, autonomous mine dump simulation system. It models multiple haul trucks traversing a configurable dump polygon, planning optimal paths, avoiding collisions, running deep-learning obstacle classification, unloading payloads, and building terrain heights dynamically—all rendered live in a 3D browser dashboard.

---

## 1. System Architecture

The simulation is built using a decoupled backend services architecture with a live React frontend:

```mermaid
graph TD
    ReactUI[React 3D Dashboard - Port 5173] -->|WebSockets / HTTP GET| DumpMapServer[DumpMap Server - Port 8000]
    TruckAgentServer[Truck Agent Server - Port 8001] -->|HTTP GET /state| DumpMapServer
    TruckAgentServer -->|HTTP POST /reserve, /dump, /truck_pos| DumpMapServer
    
    subgraph Truck Agent Thread Loop (Per Truck)
        StateCheck{State Check}
        StateCheck -->|HAUL_ROAD| TargetAssign[SpotIQ Target Selection] --> Reserve[Atomic Reservation Mutex]
        StateCheck -->|APPROACHING| Scan[PileNet Scan: PointNet/Rule-based] --> Move[Move along Path]
        StateCheck -->|DUMPING| WaitDump[Wait 3 cycles & unload]
        StateCheck -->|EXITING| BuildExit[Compute Exit route] --> MoveExit[Move to Exit road]
        
        Scan -->|Conflict / Path Block| Replan[Path Replanner]
        Replan -->|1. Turn Constraint| HybridA[Hybrid A* Search]
        Replan -->|2. Grid Fallback| BFS[BFS Finder]
    end
```

### Components
1. **DumpMap Server (Port 8000)**: Serves as the central state coordinator and database registry. It holds the grid representation, current height-map heights, active reservations, and truck registry. It broadcasts updates to the React UI at **10 Hz** via SocketIO.
2. **Truck Agent Server (Port 8001)**: Manages independent threads for each configured truck (T01, T02, T03). Each truck executes its decision loop concurrently.
3. **React Frontend (Port 5173)**: React 19 + Three.js (React Three Fiber) live 3D visualiser. Streams real-time positions, paths, and height modifications.

---

## 2. Directory Structure & Codebase Map

- **`config/dump_config.json`**: Configures all physical parameters (grid bounds, polygon boundaries, truck specifications like speeds, dimensions, turning radii, and safety guidelines).
- **`dumpmap_server/`**:
  - `server.py`: FastAPI + Uvicorn server, manages the REST endpoints (`/state`, `/reserve`, `/release`, `/dump`, `/truck_pos`, `/truck_clear`) and SocketIO streaming.
  - `dumpmap.py`: Grid layout representation, tracking height increments and occupancy cells.
  - `safezone.py`: Evaluates safe dumping by validating cell slope caps (max 25°) and height limits (max 18m).
- **`truck_agent_server/`**:
  - `server.py`: Launches autonomous threads and exposes monitoring endpoints (`/status`).
  - `truck_agent.py`: Principal decision loop state machine.
  - `spotiq.py`: Heuristic target assigner and BFS pathfinder.
  - `hybrid_a_star.py`: Turning-radius-restricted vehicle pathfinder.
  - `pilenet_model.py`: PointNet PyTorch architecture for 3D point cloud classification.
- **`frontend/`**:
  - Contains the React + Vite source code, loading 3D meshes of the haulage area and animating trucks and pile heights based on 10Hz updates.

---

## 3. Truck Life-Cycle State Machine

Trucks progress sequentially through the following states:

1. **`HAUL_ROAD`**: The truck spawns on the entry road. It calls the SpotIQ engine to choose a candidate dump spot, then attempts to atomically acquire a reservation mutex for that spot on the DumpMap server.
2. **`APPROACHING`**: The truck follows the calculated route towards the target dump spot. Each step, it scans for collisions and path blockages.
3. **`DUMPING`**: The truck arrives at its target, waits 3 simulation cycles, and posts a dump request to Port 8000, unloading its payload and raising the grid height at the coordinates.
4. **`EXITING`**: The truck computes a route to the exit road and moves out of the active polygon.
5. **`DONE`**: The truck resets its state and schedules a respawn back on the entry road.

---

## 4. Pathfinding & Conflict Resolution

### A. SpotIQ Selection Heuristic (`spotiq.py`)
SpotIQ recommends optimal dump targets using a weighted scoring model:
- **Volume capacity**: Prefers spots with remaining depth.
- **Payload scaling**: Large trucks are sent to open zones, small trucks fill edge cells.
- **Pile adjacency**: Prefers spots touching existing piles to build continuous piles.
- **Kinematic feasibility**: Rejects cells that are too narrow for the truck to make a reverse-turn approach.
- **BFS connectivity**: Verifies that dumping does not segment or isolate the polygon.

### B. Proactive Collision Avoidance (`truck_agent.py`)
To prevent head-on blocks and deadlocks:
- **Inside the Polygon (Col 10 to 45)**: The entire upcoming paths of other trucks are marked as blocked, preventing vehicles from intersecting paths in the open dumping yard.
- **On Roads (Col <= 10 or >= 45)**: Only the first `3` cells of other trucks' paths are blocked, allowing vehicles to form close-packed queues.
- If a truck's path intersects with another truck's planned path or footprint during lookahead scanning, it registers a collision and triggers a path recalculation immediately.

### C. Pathfinder Strategy (Hybrid A* + BFS Fallback)
1. **Hybrid A*** (`hybrid_a_star.py`): Generates smooth, kinematically feasible trajectories respecting the truck's turning radius. It plans routes on a modified occupancy grid where static walls, other trucks, and other trucks' paths are marked as blocked, but roads/lanes (values `5`, `6`, `7`) remain passable.
2. **BFS safety-margin fallback** (`spotiq.py`): If Hybrid A* fails to find a solution, the system falls back to BFS, iteratively decrementing safety margins (from `safety_margin` down to `0`) until a path is resolved, preventing trucks from getting trapped.

---

## 5. Machine Learning Scanner (PileNet / PointNet)

If a PyTorch checkpoint is present, trucks run neural network inference to classify lookahead cells:
- **Window extraction**: A $3 \times 3$ grid is sampled around a lookahead coordinate.
- **Point Cloud Translation**: Grid cell occupancy (truck height mapped to $5.0\text{m}$) and terrain elevations are mapped into a 9-point 3D point cloud (`shape (1, 3, 9)`).
- **PointNet Classification**: Classified into one of three classes:
  - **Class 0 (FREE)**: Safe to pass.
  - **Class 1 (TRUCK)**: Collision triggers a repath.
  - **Class 2 (PILE)**: Treat as obstacle (triggers a repath if within immediate bumper range).
- **Rule-based fallback**: Used if PyTorch is not present.

---

## 6. Performance & Scale Optimizations

1. **Cached Model Loader**: Re-loading PyTorch model files and checkpoints from disk every cycle inside the step function was identified as a major bottleneck. The model is now loaded **once** in the thread constructor.
2. **A* Lookups ($O(1)$ Complexity)**: Pre-calculates safety margin offsets for all blocked cells before launching the Hybrid A* search queue, reducing the inner loop obstacle check from $O(\text{margin}^2)$ to a set lookup.
