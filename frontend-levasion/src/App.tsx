import { useEffect } from 'react';
import { BrowserRouter, Routes, Route, Link, Navigate } from 'react-router-dom';
import Explore from './pages/Explore';
import Planner from './pages/Planner';
import { recordPilotEvent } from './lib/pilotAnalytics';
import PilotTransparency from './components/PilotTransparency';

function App() {
  useEffect(() => {
    recordPilotEvent('visit');
  }, []);

  return (
    <BrowserRouter>
      <div className="min-h-screen bg-black text-white font-sans flex flex-col">
        <header className="p-6 border-b border-gray-800 flex justify-between items-center bg-zinc-900">
          <h1 className="text-2xl font-light tracking-widest bg-gradient-to-r from-amber-200 to-amber-500 bg-clip-text text-transparent">L'ÉVASION</h1>
          <nav className="flex gap-8 text-sm uppercase tracking-wide">
            <Link to="/" className="hover:text-amber-400 transition-colors">Explore</Link>
            <Link to="/planner" className="hover:text-amber-400 transition-colors">Planner</Link>
          </nav>
        </header>
        <main className="flex-1 overflow-auto">
          <Routes>
            <Route path="/" element={<Explore />} />
            <Route path="/planner" element={<Planner />} />
            <Route path="/profile" element={<Navigate to="/planner" replace />} />
            <Route path="/checkout" element={<Navigate to="/planner" replace />} />
          </Routes>
        </main>
        <PilotTransparency />
      </div>
    </BrowserRouter>
  );
}

export default App;
