import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, SlidersHorizontal, Trash2 } from 'lucide-react';
import minimalist from '../assets/stitch/minimalist-brutalism.jpg';
import alpine from '../assets/stitch/alpine-sanctuary.jpg';
import desert from '../assets/stitch/desert-isolation.jpg';
import { ACCOUNT_SESSION_CHANGED_EVENT, BOOKING_AUTH_TOKEN_CHANGED_EVENT, clearConfiguredAuthToken, getConfiguredAuthToken } from '../lib/api';
import { accountSession, logoutAccount } from '../lib/account';
import PriceWatchPanel from '../components/PriceWatchPanel';
import { deleteMemberItinerary, loadMemberItineraries, loadMemberPreferences, MEMBER_TRAVEL_STYLES, saveMemberPreferences } from '../lib/member';
import type { MemberItinerary, MemberTravelStyle } from '../lib/types';
import './profile.css';

const styleImages = { 'Minimalist Brutalism': minimalist, 'Alpine Sanctuary': alpine, 'Desert Isolation': desert } satisfies Record<MemberTravelStyle, string>;
function friendlyError(error: unknown): string {
  if (error instanceof Error && error.message) {
    if (/\b401\b|unauthori[sz]ed|authentication required|invalid token/i.test(error.message)) return 'This invitation is not valid for member access. Enter a current pilot invite and try again.';
    return error.message;
  }
  return 'Member details could not be loaded. Please try again.';
}

export default function Profile() {
  const navigate = useNavigate();
  const [authenticated, setAuthenticated] = useState(false);
  const [displayName, setDisplayName] = useState('');
  const [savedDisplayName, setSavedDisplayName] = useState('');
  const [selectedStyle, setSelectedStyle] = useState<MemberTravelStyle | null>(null);
  const [savedStyle, setSavedStyle] = useState<MemberTravelStyle | null>(null);
  const [refining, setRefining] = useState(false);
  const [itineraries, setItineraries] = useState<MemberItinerary[]>([]);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const load = () => {
      const inviteToken = getConfiguredAuthToken();
      requestRef.current?.abort(); requestRef.current = null;
      setAuthenticated(false); setDisplayName(''); setSavedDisplayName(''); setSelectedStyle(null); setSavedStyle(null); setItineraries([]); setError(null); setSaveMessage(null);
      const controller = new AbortController(); requestRef.current = controller; setLoading(true);
      void accountSession().then((session) => {
        if (controller.signal.aborted) return null;
        // An account cookie is the preferred member identity. An explicit invite
        // remains supported only as a legacy fallback; it never creates account access.
        if (!session.authenticated && !inviteToken) return null;
        setAuthenticated(true);
        return Promise.all([loadMemberPreferences(controller.signal), loadMemberItineraries(controller.signal)]);
      }).then((result) => {
        if (!result || controller.signal.aborted) return;
        const [preferences, saved] = result;
        if (controller.signal.aborted) return;
        const name = preferences.display_name || ''; const style = preferences.travel_style || null;
        setDisplayName(name); setSavedDisplayName(name); setSelectedStyle(style); setSavedStyle(style); setItineraries(saved); setError(null);
      }).catch((cause: unknown) => {
        if (controller.signal.aborted) return;
        if (!inviteToken) { setAuthenticated(false); setError(friendlyError(cause)); return; }
        // Keep explicit invite-only member compatibility when the account
        // endpoint is unavailable; this does not create or imply an account.
        setAuthenticated(true);
        void Promise.all([loadMemberPreferences(controller.signal), loadMemberItineraries(controller.signal)]).then(([preferences, saved]) => {
          if (controller.signal.aborted) return;
          const name = preferences.display_name || ''; const style = preferences.travel_style || null;
          setDisplayName(name); setSavedDisplayName(name); setSelectedStyle(style); setSavedStyle(style); setItineraries(saved); setError(null);
        }).catch((fallbackCause: unknown) => { if (!controller.signal.aborted) setError(friendlyError(fallbackCause)); });
      }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    };
    load(); window.addEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, load); window.addEventListener(ACCOUNT_SESSION_CHANGED_EVENT, load);
    return () => { window.removeEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, load); window.removeEventListener(ACCOUNT_SESSION_CHANGED_EVENT, load); requestRef.current?.abort(); };
  }, []);

  const updatePreferences = async () => {
    if (!authenticated || saving) return;
    setSaving(true); setSaveMessage(null); setError(null);
    try {
      const response = await saveMemberPreferences({ display_name: displayName.trim() || null, travel_style: selectedStyle });
      const name = response.display_name || ''; const style = response.travel_style || null;
      setDisplayName(name); setSavedDisplayName(name); setSelectedStyle(style); setSavedStyle(style); setSaveMessage('Your member preferences are saved.');
    } catch (cause) { setError(friendlyError(cause)); } finally { setSaving(false); }
  };
  const removeItinerary = async (id: number) => {
    if (deletingId !== null) return;
    setDeletingId(id); setError(null);
    try { await deleteMemberItinerary(id); setItineraries((current) => current.filter((item) => item.id !== id)); }
    catch (cause) { setError(friendlyError(cause)); } finally { setDeletingId(null); }
  };
  const clearMemberSession = async () => {
    try { await logoutAccount(); } catch { /* Clear local member state even if the server session already expired. */ } finally { clearConfiguredAuthToken(); }
  };
  const dirty = displayName.trim() !== savedDisplayName || selectedStyle !== savedStyle;

  return <div className="profile-page"><div className="profile-page__main">
    <header className="profile-page__intro"><span className="profile-page__eyebrow">Member Atelier</span><span className="profile-page__eyebrow">Account access</span><h1>{authenticated && displayName ? `Welcome, ${displayName}` : authenticated ? 'Your member atelier' : 'Member access'}</h1><p>{authenticated ? 'A private place to keep your considered preferences and return to journeys you have chosen to save.' : 'Sign in with your account from the Log In button above to load private preferences and saved journeys.'}</p>{authenticated && <button type="button" className="profile-page__signout" onClick={() => void clearMemberSession()}>Clear member session</button>}</header>
    {!authenticated && <section className="profile-page__access" aria-labelledby="member-access-title"><h2 id="member-access-title">No member data is loaded</h2><p>Your saved journeys and preferences appear here only after a valid invitation is entered. Nothing is shown from another member.</p></section>}
    {authenticated && loading && <p className="profile-page__status" role="status" aria-live="polite">Loading your member atelier…</p>}
    {authenticated && error && <p className="profile-page__status profile-page__status--error" role="alert">{error}</p>}
    {authenticated && !loading && <>
      <section className="profile-page__section" id="aesthetic-profile" aria-labelledby="aesthetic-profile-title"><header className="profile-page__section-head"><h2 id="aesthetic-profile-title">Aesthetic Profile</h2><button type="button" className="profile-page__refine" onClick={() => setRefining((value) => !value)} aria-expanded={refining}>Refine <SlidersHorizontal size={15} aria-hidden="true" /></button></header>
        {refining && <div className="profile-page__preferences" role="group" aria-label="Aesthetic preference">{MEMBER_TRAVEL_STYLES.map((preference) => <button key={preference} type="button" className={selectedStyle === preference ? 'is-selected' : ''} onClick={() => setSelectedStyle(preference)}>{preference}</button>)}</div>}
        <div className="profile-page__grid">{MEMBER_TRAVEL_STYLES.map((preference, index) => <button key={preference} type="button" className={`profile-card ${index === 0 ? 'profile-card--feature' : ''} ${selectedStyle === preference ? 'is-selected' : ''}`} onClick={() => setSelectedStyle(preference)} aria-pressed={selectedStyle === preference}><img src={styleImages[preference]} alt="" /><span className="profile-card__shade" /><span className="profile-card__copy"><small>{selectedStyle === preference ? 'Selected style' : 'Travel style'}</small><strong>{preference}</strong></span></button>)}</div>
        <div className="profile-page__save-row"><p className="profile-page__selection" aria-live="polite">Current preference: <strong>{selectedStyle || 'Not selected'}</strong></p><button type="button" className="profile-page__save" disabled={!dirty || saving} onClick={() => void updatePreferences()}>{saving ? 'Saving…' : 'Save preferences'}</button></div>{saveMessage && <p className="profile-page__status" role="status">{saveMessage}</p>}
      </section>
      <section className="profile-page__section" id="journeys" aria-labelledby="saved-journeys-title"><header className="profile-page__section-head"><h2 id="saved-journeys-title">Saved journeys</h2><span className="profile-page__count">{itineraries.length} saved</span></header>{itineraries.length === 0 ? <div className="profile-page__empty"><h3>No saved journeys yet</h3><p>Complete a real flight search, then choose Save itinerary to keep its compact route details here.</p><Link to="/planner" className="profile-page__cta">Open Planner <ArrowRight size={16} aria-hidden="true" /></Link></div> : <div className="profile-page__itineraries">{itineraries.map((itinerary) => <article className="profile-itinerary" key={itinerary.id}><div><span className="profile-page__eyebrow">Saved journey</span><h3>{itinerary.title}</h3><p>{[itinerary.origin, itinerary.destination].filter(Boolean).join(' → ') || 'Route details saved'}{itinerary.start_date ? ` · ${itinerary.start_date}` : ''}</p><small>{itinerary.segments.length} flight option{itinerary.segments.length === 1 ? '' : 's'} retained</small></div><div className="profile-itinerary__actions"><button type="button" onClick={() => navigate('/planner', { state: { query: itinerary.notes || itinerary.title } })}>Reopen</button><button type="button" className="profile-itinerary__delete" aria-label={`Delete ${itinerary.title}`} disabled={deletingId === itinerary.id} onClick={() => void removeItinerary(itinerary.id)}><Trash2 size={15} aria-hidden="true" />{deletingId === itinerary.id ? 'Deleting…' : 'Delete'}</button></div></article>)}</div>}</section>
      <PriceWatchPanel enabled={Boolean(getConfiguredAuthToken())} />
    </>}
    <section className="profile-page__next"><div><span className="profile-page__eyebrow">Continue curating</span><h2>Shape the next chapter.</h2></div><Link to="/planner" className="profile-page__cta">Open Planner <ArrowRight size={16} aria-hidden="true" /></Link><Link to="/checkout" className="profile-page__preview">View authorization preview</Link></section>
  </div></div>;
}
