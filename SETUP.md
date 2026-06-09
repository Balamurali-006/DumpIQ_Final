# Setup & Run Guide — DumpIQ V2

You can set up and run the simulation stack using the automated scripts or by running the commands manually.

---

## 🚀 Quick Setup (Automated)

Double-click on **`setup.bat`** in the project root folder. 

This will automatically:
1. Verify Python & Node.js are installed.
2. Create the Python virtual environment (`venv`).
3. Upgrade `pip` and install all requirements from `requirements.txt`.
4. Install frontend npm dependencies in the `frontend/` directory.

---

## 🛠️ Manual Setup Commands

If you prefer to run the setup commands manually in your terminal, execute the following from the `DumpIQ ( Deep )` root directory:

### 1. Python Environment Setup
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Frontend Environment Setup
```powershell
# Navigate to frontend folder
cd frontend

# Install package dependencies
npm install

# Return to root folder
cd ..
```

---

## 🏃 Running the Simulation

### Option A: One-Command Startup (Recommended)
Open **PowerShell** in the root directory and run:
```powershell
.\start.ps1
```
*If you get an execution policy warning:*
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```
Press `Ctrl+C` in that PowerShell terminal to stop all running servers cleanly.

### Option B: Manual Startup (3 separate terminals)

1. **Terminal 1: DumpMap Server (Port 8000)**
   ```powershell
   .\venv\Scripts\python.exe dumpmap_server/server.py
   ```

2. **Terminal 2: Truck Agent Server (Port 8001)**
   ```powershell
   .\venv\Scripts\python.exe truck_agent_server/server.py
   ```

3. **Terminal 3: React Dashboard (Port 5173)**
   ```powershell
   cd frontend
   npm run dev -- --open
   ```
