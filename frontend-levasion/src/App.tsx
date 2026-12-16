import { useEffect, useState } from 'react';
import { BrowserRouter, Routes, Route, Link, Navigate } from 'react-router-dom';
import Explore from './pages/Explore';
import Planner from './pages/Planner';
import Profile from './pages/Profile';
import Checkout from './pages/Checkout';
import { recordPilotEvent } from './lib/pilotAnalytics';
import { clearConfiguredAuthToken, setConfiguredAuthToken } from './lib/api';
import PilotTransparency from './components/PilotTransparency';
import './index.css';
function App() {
  const openPilotInfo = () => { (document.querySelector('.pilot-transparency__toggle') as HTMLButtonElement | null)?.click(); };
  const [loginOpen, setLoginOpen] = useState(false); const [invite, setInvite] = useState('');
  useEffect(() => { recordPilotEvent('visit'); }, []);
  const saveInvite = () => { if (setConfiguredAuthToken(invite)) { setInvite(''); setLoginOpen(false); } };
  return <BrowserRouter><div className="app-shell"><header className="site-header"><Link to="/" className="brand">L&apos;ÉVASION</Link><nav><Link to="/" className="active">Explore</Link><Link to="/planner">Planner</Link><Link to="/profile">Itineraries</Link></nav><button className="login-link" type="button" onClick={() => setLoginOpen(true)}>Log In</button></header><main><Routes><Route path="/" element={<Explore />} /><Route path="/planner" element={<Planner />} /><Route path="/profile" element={<Profile />} /><Route path="/checkout" element={<Checkout />} /><Route path="*" element={<Navigate to="/" replace />} /></Routes></main><footer className="site-footer"><strong>L&apos;ÉVASION</strong><div><button type="button" onClick={openPilotInfo}>Privacy &amp; help</button><Link to="/#journal">Journal</Link></div><small>© 2024 L&apos;ÉVASION DIGITAL CONCIERGE.</small></footer><PilotTransparency />{loginOpen && <div className="login-backdrop" onClick={() => setLoginOpen(false)}><section className="login-dialog" role="dialog" aria-modal="true" aria-labelledby="login-title" onClick={e => e.stopPropagation()}><button type="button" className="login-close" onClick={() => setLoginOpen(false)} aria-label="Close">×</button><span className="eyebrow">Private access</span><h2 id="login-title">Enter your invitation</h2><p>This pilot uses an invite code, validated only when you search for a journey. No account or payment details are created here.</p><input aria-label="Invitation code" value={invite} onChange={e => setInvite(e.target.value)} placeholder="Invitation code" /><button type="button" onClick={saveInvite} disabled={!invite.trim()}>Validate invite</button><button type="button" className="clear-invite" onClick={() => { clearConfiguredAuthToken(); setInvite(''); }}>Clear saved invite</button></section></div>}</div></BrowserRouter>;
}
export default App;
