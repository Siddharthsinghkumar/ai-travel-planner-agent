import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { BrowserRouter, Link, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import Explore from './pages/Explore';
import Journey from './pages/Journey';
import Planner from './pages/Planner';
import Profile from './pages/Profile';
import Checkout from './pages/Checkout';
import { recordPilotEvent } from './lib/pilotAnalytics';
import { clearConfiguredAuthToken, setConfiguredAuthToken } from './lib/api';
import PilotTransparency from './components/PilotTransparency';
import AccountDialog from './components/AccountDialog';
import AccountAction from './pages/AccountAction';
import './index.css';

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function useDialogKeyboard(open: boolean, dialogRef: RefObject<HTMLElement | null>, onClose: () => void, returnRef?: RefObject<HTMLElement | null>) {
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const returnElement = returnRef?.current;
    const dialog = dialogRef.current;
    const focusFirst = () => {
      const first = dialog?.querySelector<HTMLElement>(FOCUSABLE);
      (first || dialog)?.focus();
    };
    const frame = window.requestAnimationFrame(focusFirst);
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); onClose(); return; }
      if (event.key !== 'Tab' || !dialog) return;
      const focusable = [...dialog.querySelectorAll<HTMLElement>(FOCUSABLE)];
      if (!focusable.length) return;
      const first = focusable[0]; const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener('keydown', onKeyDown);
      window.requestAnimationFrame(() => (returnElement || previous)?.focus());
    };
  }, [dialogRef, onClose, open, returnRef]);
}

function HomeRoute() {
  const { hash } = useLocation();
  return hash === '#explore' || hash === '#journal' ? <Explore /> : <Journey />;
}

function TermsDialog({ onClose }: { onClose: () => void }) {
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const close = useCallback(() => onClose(), [onClose]);
  useDialogKeyboard(true, dialogRef, close, closeRef);
  return <div className="site-dialog-backdrop" onClick={onClose}><section ref={dialogRef} className="site-dialog" role="dialog" aria-modal="true" aria-labelledby="terms-title" aria-describedby="terms-description" tabIndex={-1} onClick={(event) => event.stopPropagation()}><button ref={closeRef} type="button" className="site-dialog__close" onClick={onClose} aria-label="Close pilot terms">×</button><span className="eyebrow">L’ÉVASION pilot</span><h2 id="terms-title">Pilot terms of service</h2><p id="terms-description">This is a free exploratory pilot, not a booking service. We do not sell tickets, guarantee availability or prices, or create an account or payment record here.</p><p>Searches may use a real flight provider and local or cloud AI configured for the pilot. Review the provider’s own terms, fare rules, privacy notice, and final purchase page before acting. Do not enter passport, payment, contact, or other sensitive details in a trip request.</p><button type="button" className="site-dialog__action" onClick={onClose}>I understand</button></section></div>;
}

function SiteFooter({ onTerms, openPilotInfo }: { onTerms: () => void; openPilotInfo: () => void }) {
  return <footer className="site-footer"><div className="site-footer__intro"><strong>L’ÉVASION</strong><p>The World’s Most Refined Digital Travel Atelier.</p></div><div className="site-footer__column"><h2>Concierge</h2><Link to="/#explore">Explore</Link><Link to="/planner">Planner</Link><Link to="/profile">Itineraries</Link></div><div className="site-footer__column"><h2>Connect</h2><Link to="/#journal">Journal</Link><button type="button" onClick={openPilotInfo}>Privacy Policy &amp; pilot help</button><button type="button" onClick={onTerms}>Terms of Service</button></div><div className="site-footer__column"><h2>Membership</h2><Link to="/profile">Member Access</Link><p className="site-footer__note">A small, invitation-only learning pilot.</p></div><div className="site-footer__bottom"><small>© 2026 L’ÉVASION DIGITAL CONCIERGE.</small><span className="site-footer__marks" aria-hidden="true"><span>◇</span><span>◌</span><span>✦</span></span></div></footer>;
}

function SiteFrame() {
  const location = useLocation();
  const [loginOpen, setLoginOpen] = useState(false);
  const [inviteOpen, setInviteOpen] = useState(false);
  const [termsOpen, setTermsOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [invite, setInvite] = useState('');
  const loginTrigger = useRef<HTMLButtonElement>(null);
  const loginDialog = useRef<HTMLElement>(null);
  const mobileMenuTrigger = useRef<HTMLButtonElement>(null);
  const closeLogin = useCallback(() => setLoginOpen(false), []);
  useDialogKeyboard(loginOpen, loginDialog, closeLogin, loginTrigger);

  useEffect(() => {
    if (!mobileMenuOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      setMobileMenuOpen(false);
      window.requestAnimationFrame(() => mobileMenuTrigger.current?.focus());
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [mobileMenuOpen]);

  useEffect(() => { recordPilotEvent('visit'); }, []);
  useEffect(() => {
    const title = location.pathname === '/' && location.hash === '#explore'
      ? 'L’ÉVASION | Visions of Escape'
      : location.pathname === '/' && location.hash === '#journal'
        ? 'L’ÉVASION | Journal'
        : location.pathname === '/planner'
          ? 'L’ÉVASION | Planner'
          : location.pathname === '/profile'
            ? 'L’ÉVASION | Member Atelier'
            : location.pathname === '/checkout'
              ? 'L’ÉVASION | Checkout Preview'
              : 'L’ÉVASION | Digital Concierge';
    document.title = title;
  }, [location.hash, location.pathname]);

  const openPilotInfo = () => { (document.querySelector('.pilot-transparency__toggle') as HTMLButtonElement | null)?.click(); };
  const home = location.pathname === '/';
  const exploreActive = home;

  return <div className="app-shell"><a className="skip-link" href="#main-content">Skip to content</a><header className="site-header"><Link to="/" className="brand" aria-label="L’ÉVASION digital concierge home" onClick={() => setMobileMenuOpen(false)}>L’ÉVASION</Link><nav id="primary-navigation" className={mobileMenuOpen ? 'is-open' : undefined} aria-label="Primary navigation"><Link to="/#explore" className={exploreActive ? 'active' : undefined} onClick={() => setMobileMenuOpen(false)}>Explore</Link><Link to="/planner" onClick={() => setMobileMenuOpen(false)}>Planner</Link><Link to="/profile" onClick={() => setMobileMenuOpen(false)}>Itineraries</Link></nav><div className="site-header__actions"><button ref={loginTrigger} className="login-link" type="button" onClick={() => setLoginOpen(true)}>Log In</button><Link className="member-link" to="/profile" onClick={() => setMobileMenuOpen(false)}>Member Access</Link><button ref={mobileMenuTrigger} className="mobile-menu-toggle" type="button" aria-expanded={mobileMenuOpen} aria-controls="primary-navigation" aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'} onClick={() => setMobileMenuOpen((open) => !open)}><span aria-hidden="true">{mobileMenuOpen ? '×' : 'Menu'}</span></button></div></header><main id="main-content"><Routes><Route path="/" element={<HomeRoute />} /><Route path="/planner" element={<Planner />} /><Route path="/profile" element={<Profile />} /><Route path="/checkout" element={<Checkout />} /><Route path="/account/verify" element={<AccountAction kind="verify" />} /><Route path="/account/reset" element={<AccountAction kind="reset" />} /><Route path="*" element={<Navigate to="/" replace />} /></Routes></main><SiteFooter onTerms={() => setTermsOpen(true)} openPilotInfo={openPilotInfo} /><PilotTransparency />{loginOpen && <AccountDialog onClose={closeLogin} onInvite={() => { setLoginOpen(false); setInviteOpen(true); }} />}{inviteOpen && <div className="site-dialog-backdrop" onClick={() => setInviteOpen(false)}><section ref={loginDialog} className="site-dialog login-dialog" role="dialog" aria-modal="true" aria-labelledby="invite-title" onClick={(event) => event.stopPropagation()}><button type="button" className="site-dialog__close" onClick={() => setInviteOpen(false)} aria-label="Close pilot invitation">×</button><span className="eyebrow">Private pilot access</span><h2 id="invite-title">Enter your invitation</h2><p>This invitation unlocks pilot searches only. It is separate from your account.</p><label htmlFor="invite-code">Invitation code</label><input id="invite-code" type="password" autoComplete="one-time-code" value={invite} onChange={(event) => setInvite(event.target.value)} /><button type="button" className="site-dialog__action" onClick={() => { if (setConfiguredAuthToken(invite)) { setInvite(''); setInviteOpen(false); } }} disabled={!invite.trim()}>Save pilot invitation</button><button type="button" className="site-dialog__secondary" onClick={() => { clearConfiguredAuthToken(); setInvite(''); }}>Clear saved invitation</button></section></div>}{termsOpen && <TermsDialog onClose={() => setTermsOpen(false)} />}</div>;
}

function App() { return <BrowserRouter><SiteFrame /></BrowserRouter>; }
export default App;
