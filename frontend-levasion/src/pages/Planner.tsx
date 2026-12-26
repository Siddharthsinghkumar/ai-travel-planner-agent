import { useStreamingPlan } from '../hooks/useStreamingPlan';
import { useLocation } from 'react-router-dom';
import { useRef, useState, type FormEvent, type CSSProperties } from 'react';
import FlightResults from '../components/FlightResults';
import SearchInviteForm from '../components/SearchInviteForm';
import { recordPilotEvent } from '../lib/pilotAnalytics';
import { hasConfiguredAuthToken } from '../lib/api';
import { buildSavedItinerary, saveMemberItinerary } from '../lib/member';
import suiteImage from '../assets/stitch/milan-suite.jpg';
import travelerImage from '../assets/stitch/atelier-traveler-portrait.jpg';
import womanImage from '../assets/stitch/atelier-woman-portrait.jpg';
import './planner-atelier.css';
import './planner-results.css';

export default function Planner() {
  const location = useLocation();
  const initialQuery = typeof location.state?.query === 'string' ? location.state.query : '';
  const [query, setQuery] = useState(initialQuery);
  const [submittedQuery, setSubmittedQuery] = useState(initialQuery.trim());
  const { start, cancel, tokens, isStreaming, error, inviteStatus, reasoningSteps, finalJson } = useStreamingPlan();
  const [savingItinerary, setSavingItinerary] = useState(false);
  const [savedItineraryId, setSavedItineraryId] = useState<number | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  // isStreaming is state, so two submit events in the same tick can otherwise
  // both observe false before React commits the first start().
  const submitLockRef = useRef(false);

  const handleSearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const request = query.trim();
    if (!request || isStreaming || submitLockRef.current) return;
    submitLockRef.current = true;
    recordPilotEvent('search_submitted');
    setSubmittedQuery(request);
    void start({ user_query: request }).finally(() => {
      submitLockRef.current = false;
    });
  };

  const retrySearch = () => {
    const request = submittedQuery.trim();
    if (!request || isStreaming || submitLockRef.current) return;
    submitLockRef.current = true;
    void start({ user_query: request }).finally(() => { submitLockRef.current = false; });
  };

  const debugResults = finalJson?.debug_info;
  const isPlanFailure = Boolean(finalJson && (finalJson.failure_reason === 'no_flights' || finalJson.error));
  const hasFlights = Boolean(
    finalJson && !isPlanFailure && (
      finalJson.best_flight ||
      finalJson.top_flights?.length ||
      finalJson.all_flights?.length ||
      debugResults?.all_flights?.length ||
      debugResults?.top_flights?.length
    )
  );
  const isNoFlights = finalJson?.failure_reason === 'no_flights' || Boolean(finalJson?.no_flights_reason);
  const showingExample = !query.trim() && !finalJson && !error && !isStreaming;

  const saveItinerary = async () => {
    if (!finalJson || !hasFlights || savingItinerary) return;
    if (!hasConfiguredAuthToken()) {
      setSaveMessage('Enter your pilot invite before saving a journey.');
      return;
    }
    setSavingItinerary(true);
    setSaveMessage(null);
    try {
      const saved = await saveMemberItinerary(buildSavedItinerary(submittedQuery, finalJson));
      setSavedItineraryId(saved.id);
      setSaveMessage('Journey saved to your member atelier.');
    } catch (cause) {
      setSaveMessage(cause instanceof Error ? cause.message : 'This journey could not be saved. Please try again.');
    } finally {
      setSavingItinerary(false);
    }
  };

  return (
    <div className="planner-atelier">
      <header className="planner-atelier__session">
        <div><div className="planner-atelier__eyebrow">Active Session</div><h1 className="planner-atelier__title">{submittedQuery || 'Your next considered journey'}</h1><div className="planner-atelier__route"><span><i />Paris (CDG)</span><b>→</b><span className="is-active"><i />Milan (MXP)</span><b>→</b><span className="is-muted"><i />Lake Como</span></div></div>
        <div className="planner-atelier__collaborators"><div className="planner-atelier__avatars"><img src={travelerImage} alt="" /><img src={womanImage} alt="" /><span>+</span></div><small>Optional example itinerary</small></div>
      </header>
      <div className="planner-atelier__main">
        <aside className="planner-atelier__segments" aria-label="Curated segments"><div className="planner-atelier__panel-heading"><h2>Curated Segments</h2><span>≡</span></div><div className="planner-atelier__segment-list"><article><strong>✈ AF 1234 · Business</strong><small>CDG 14:00 → MXP 15:30</small><em>⠿</em></article><article><strong>⌂ Bulgari Hotel Milano</strong><small>Superior Suite · 3 Nights</small><em>⠿</em></article><article><strong>▱ Private Transfer</strong><small>MXP → City Center</small><em>⠿</em></article></div><div className="planner-atelier__catalog"><span>⌕</span><p>Need more options?</p><button type="button" disabled>Browse Catalog</button></div></aside>
        <section className="planner-atelier__canvas">
        <h2 className="sr-only">Planner Workspace</h2>
        <form onSubmit={handleSearch} className="planner-atelier__form">
          <label htmlFor="trip-query" className="planner-atelier__label">Your trip request</label>
          <textarea 
            id="trip-query"
            className="planner-atelier__input"
            rows={4}
            placeholder="Tell me your dream destination..."
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
          <div className="planner-atelier__actions">
            <button
              type="submit"
              disabled={!query.trim() || isStreaming}
              className="planner-atelier__primary"
            >
              {isStreaming ? 'Planning…' : 'Generate Itinerary'}
            </button>
            {isStreaming && (
              <button type="button" onClick={cancel} className="planner-atelier__secondary">
                Stop
              </button>
            )}
          </div>
        </form>
        
        {error && !inviteStatus && (
          <div role="alert" className="planner-atelier__alert">
            {error}
          </div>
        )}

        {inviteStatus && <SearchInviteForm status={inviteStatus} onRetry={retrySearch} />}

        {showingExample && <div className="planner-atelier__example" aria-label="Optional example itinerary"><div className="planner-atelier__day-heading"><h3>Day 1: Arrival</h3><span>Oct 12 · EXAMPLE</span></div><div className="planner-atelier__timeline"><article className="planner-atelier__timeline-card"><span className="planner-atelier__dot">✈</span><div><small>Air France · Business</small><h3>Arrival in Milan <time>15:30</time></h3><p>CDG (Terminal 2E) <b>→</b> MXP (Terminal 1)</p></div></article><article className="planner-atelier__timeline-card planner-atelier__hotel" style={{ '--suite-image': `url(${suiteImage})` } as CSSProperties}><span className="planner-atelier__dot">⌂</span><div><small>Check-in · Optional example</small><h3>Bulgari Hotel Milano</h3><p>A refined oasis in the heart of the city, featuring private gardens and considered service.</p><div><mark>Superior Suite</mark><mark>3 Nights</mark></div></div></article><div className="planner-atelier__drop">＋ <span>Drop segment here</span></div></div></div>}

        <div className="planner-atelier__insights-inline">
          <h3 className="planner-atelier__section-title">Concierge Insights</h3>
          <div aria-live="polite" className="planner-atelier__narrative">
            {tokens || finalJson?.llm_response || (isStreaming ? 'Planning your trip…' : !finalJson && !error ? 'Enter a trip request to get started.' : '')}
          </div>
          {finalJson && !hasFlights && !error && !isStreaming && (
            <p role="status" className="planner-atelier__empty">
              {isNoFlights
                ? 'No matching flights were found. Try changing the route, dates, or constraints.'
                : 'The plan completed without flight options to display.'}
            </p>
          )}
        </div>

        {finalJson && hasFlights && !error && !isStreaming && (
          <>
            <FlightResults plan={finalJson} query={submittedQuery} />
            <section className="planner-atelier__save" aria-label="Save itinerary">
              <div><h3>Keep this journey</h3><p>Save the submitted trip and compact flight details to your private member atelier. Provider links, tokens, and raw responses are never stored.</p></div>
              <button data-testid="save-itinerary" type="button" disabled={savingItinerary || savedItineraryId !== null} onClick={() => void saveItinerary()}>{savedItineraryId !== null ? 'Journey saved' : savingItinerary ? 'Saving…' : 'Save itinerary'}</button>
              {saveMessage && <p role="status" aria-live="polite">{saveMessage}</p>}
            </section>
          </>
        )}
        </section>
        <aside className="planner-atelier__insights">
        <div className="planner-atelier__progress">
          <h3 className="planner-atelier__section-title">Search progress</h3>
          <ul className="planner-atelier__steps">
            {reasoningSteps.map((step, i) => (
              <li key={i}>
                {step}
              </li>
            ))}
          </ul>
        </div>
      </aside>
      </div>
    </div>
  );
}
