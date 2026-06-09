import React, { useState } from "react";
import { useSimulation } from "./hooks/useSimulation";
import { Scene3D } from "./components/Scene3D";
import { HUD } from "./components/HUD";
import { DumpLogPanel } from "./components/DumpLogPanel";

function App() {
  const { state, connected } = useSimulation();
  const [showDB, setShowDB] = useState(false);

  return (
    <div className="app-container">
      <Scene3D state={state} />
      <HUD state={state} connected={connected} onOpenDB={() => setShowDB(true)} />
      {showDB && <DumpLogPanel onClose={() => setShowDB(false)} />}
    </div>
  );
}

export default App;

