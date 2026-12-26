import { useEffect, useMemo, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { resetPassword, verifyAccount } from '../lib/account';
import './account.css';

export default function AccountAction({ kind }: { kind: 'verify' | 'reset' }) {
  const navigate = useNavigate();
  const location = useLocation();
  const token = useMemo(() => new URLSearchParams(location.hash.replace(/^#/, '')).get('token') || '', [location.hash]);
  const [password, setPassword] = useState('');
  const [confirmation, setConfirmation] = useState('');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (token) window.history.replaceState(null, '', `${location.pathname}${location.search}`);
  }, [location.pathname, location.search, token]);
  useEffect(() => {
    if (kind !== 'verify' || !token) return;
    void verifyAccount(token).then((result) => setMessage(result.message)).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : 'Verification could not be completed.')).finally(() => setBusy(false));
  }, [kind, token]);

  const submitReset = async (event: React.FormEvent) => {
    event.preventDefault(); setError(''); setMessage('');
    if (!token) { setError('This reset link is missing its one-use token. Request a new link.'); return; }
    if (password !== confirmation) { setError('Passwords do not match.'); return; }
    setBusy(true);
    try { setMessage((await resetPassword(token, password)).message); setPassword(''); setConfirmation(''); }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Password reset could not be completed.'); }
    finally { setBusy(false); }
  };

  return <main className="account-page"><section className="account-card" aria-labelledby="account-action-title"><span className="eyebrow">L’ÉVASION account</span><h1 id="account-action-title">{kind === 'verify' ? 'Verify your email' : 'Choose a new password'}</h1>{busy && <p role="status">Working securely…</p>}{message && <p className="account-message" role="status">{message}</p>}{error && <p className="account-error" role="alert">{error}</p>}{kind === 'reset' && <form onSubmit={(event) => void submitReset(event)} className="account-form"><label htmlFor="reset-password">New password</label><input id="reset-password" type="password" minLength={12} maxLength={256} autoComplete="new-password" value={password} onChange={(event) => setPassword(event.target.value)} required /><label htmlFor="reset-confirmation">Confirm new password</label><input id="reset-confirmation" type="password" minLength={12} maxLength={256} autoComplete="new-password" value={confirmation} onChange={(event) => setConfirmation(event.target.value)} required /><button className="site-dialog__action" disabled={busy || !token}>Reset password</button></form>}<button className="site-dialog__action" type="button" onClick={() => navigate('/profile')}>Return to member access</button><p className="account-footnote">Account access is separate from the invitation-only pilot.</p><Link to="/">Return home</Link></section></main>;
}
