
import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { Search } from 'lucide-react';

export default function Explore() {
  const navigate = useNavigate();
  const [query, setQuery] = useState('');

  const submitQuery = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const submittedQuery = query.trim();
    if (!submittedQuery) return;
    // Router state carries the query without exposing it in the URL.
    navigate('/planner', { state: { query: submittedQuery } });
  };

  return (
    <div className="flex flex-col items-center justify-center h-full p-4 md:p-8 space-y-6 md:space-y-8">
      <div className="text-center space-y-3 md:space-y-4 max-w-2xl">
        <h2 className="text-4xl md:text-5xl font-light tracking-tight">Where will you escape to?</h2>
        <p className="text-gray-400 text-base md:text-lg">Experience frictionless travel planning with your AI concierge.</p>
      </div>
      <form onSubmit={submitQuery} className="w-full max-w-3xl relative flex flex-col gap-3 md:block">
        <input 
          type="text" 
          aria-label="Describe the trip you want to plan"
          placeholder="e.g. Find me a cheap flight from Delhi to Mumbai next Friday..." 
          className="w-full bg-zinc-900 border border-gray-700 rounded-full py-3 md:py-4 px-5 md:pl-8 md:pr-44 text-base md:text-lg text-white focus:outline-none focus:border-amber-500 transition-colors placeholder-gray-500"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <button type="submit" disabled={!query.trim()} className="w-full md:w-auto md:absolute md:right-2 md:top-2 md:bottom-2 bg-amber-500 hover:bg-amber-400 disabled:opacity-50 disabled:cursor-not-allowed text-black rounded-full px-6 py-3 md:py-0 flex items-center justify-center font-medium transition-colors">
          <Search size={20} className="mr-2" />
          Plan Trip
        </button>
      </form>
    </div>
  );
}
