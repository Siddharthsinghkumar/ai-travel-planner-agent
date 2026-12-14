import { useStreamingPlan } from '../hooks/useStreamingPlan';
import { useLocation } from 'react-router-dom';
import { useRef, useState, type FormEvent } from 'react';
import FlightResults from '../components/FlightResults';
import SearchInviteForm from '../components/SearchInviteForm';
import { recordPilotEvent } from '../lib/pilotAnalytics';

export default function Planner() {
  const location = useLocation();
  const initialQuery = typeof location.state?.query === 'string' ? location.state.query : '';
  const [query, setQuery] = useState(initialQuery);
  const [submittedQuery, setSubmittedQuery] = useState(initialQuery.trim());
  const { start, cancel, tokens, isStreaming, error, inviteStatus, reasoningSteps, finalJson } = useStreamingPlan();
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

  return (
    <div className="p-8 max-w-5xl mx-auto flex flex-col md:flex-row gap-8 h-full">
      <div className="flex-1 space-y-6">
        <h2 className="text-3xl font-light">Planner</h2>
        <form onSubmit={handleSearch} className="bg-zinc-900 border border-gray-800 rounded-2xl p-6 space-y-4">
          <label htmlFor="trip-query" className="block text-sm text-gray-300">Your trip request</label>
          <textarea 
            id="trip-query"
            className="w-full bg-black border border-gray-700 rounded-xl p-4 text-white placeholder-gray-500 focus:outline-none focus:border-amber-500"
            rows={4}
            placeholder="Tell me your dream destination..."
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
          <div className="flex gap-3">
            <button
              type="submit"
              disabled={!query.trim() || isStreaming}
              className="flex-1 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 disabled:cursor-not-allowed text-black py-3 rounded-xl font-medium transition-colors"
            >
              {isStreaming ? 'Planning…' : 'Generate Itinerary'}
            </button>
            {isStreaming && (
              <button type="button" onClick={cancel} className="border border-gray-600 text-white px-5 rounded-xl hover:bg-zinc-800">
                Stop
              </button>
            )}
          </div>
        </form>
        
        {error && (
          <div role="alert" className="bg-red-900/50 border border-red-800 text-red-200 p-4 rounded-xl">
            {error}
          </div>
        )}

        {inviteStatus && <SearchInviteForm status={inviteStatus} onRetry={retrySearch} />}

        <div className="bg-zinc-900 border border-gray-800 rounded-2xl p-6 min-h-[300px]">
          <h3 className="text-xl mb-4 text-amber-500">Concierge Insights</h3>
          <div aria-live="polite" className="text-gray-300 whitespace-pre-wrap">
            {tokens || finalJson?.llm_response || (isStreaming ? 'Planning your trip…' : !finalJson && !error ? 'Enter a trip request to get started.' : '')}
          </div>
          {finalJson && !hasFlights && !error && !isStreaming && (
            <p role="status" className="mt-4 text-gray-400">
              {isNoFlights
                ? 'No matching flights were found. Try changing the route, dates, or constraints.'
                : 'The plan completed without flight options to display.'}
            </p>
          )}
        </div>

        {finalJson && hasFlights && !error && !isStreaming && (
          <FlightResults plan={finalJson} query={submittedQuery} />
        )}
      </div>
      
      <div className="w-full md:w-80 space-y-6">
        <div className="bg-zinc-900 border border-gray-800 rounded-2xl p-6 h-full">
          <h3 className="text-xl mb-4 text-amber-500">Search progress</h3>
          <ul className="space-y-3">
            {reasoningSteps.map((step, i) => (
              <li key={i} className="text-sm text-gray-400 border-l-2 border-amber-500 pl-3">
                {step}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
