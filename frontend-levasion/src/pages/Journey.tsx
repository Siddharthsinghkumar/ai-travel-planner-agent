import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Compass,
  Droplets,
  Headphones,
  Map,
  MessageCircle,
  Send,
  Settings2,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import alpineLake from '../assets/stitch/alpine-lake-dawn.png';
import blackSandBeach from '../assets/stitch/black-sand-beach.png';
import coastalLandscape from '../assets/stitch/coastal-landscape.png';
import luxuryYacht from '../assets/stitch/luxury-yacht.png';
import minimalistInterior from '../assets/stitch/minimalist-interior.png';
import PrivateCorridor from '../components/PrivateCorridor';
import './Journey.css';

const story = [
  {
    title: 'Aesthetic Mapping',
    copy: 'We distill your preferences into a unique aesthetic profile, charting routes that align not just with your schedule, but your state of mind.',
    Icon: Map,
  },
  {
    title: 'Seamless Flow',
    copy: 'From the moment you leave your door to the instant you arrive, every transition is anticipated, smoothed, and elevated.',
    Icon: Droplets,
  },
  {
    title: 'Silent Support',
    copy: 'Our concierge operates in the background—always present, never intrusive—ensuring perfection without asking for direction.',
    Icon: Headphones,
  },
];

export default function Journey() {
  const navigate = useNavigate();
  const searchRef = useRef<HTMLInputElement>(null);
  const settingsCloseRef = useRef<HTMLButtonElement>(null);
  const supportCloseRef = useRef<HTMLButtonElement>(null);
  const [query, setQuery] = useState('');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [supportOpen, setSupportOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [quietSupport, setQuietSupport] = useState(true);

  useEffect(() => {
    if (!settingsOpen && !supportOpen) return undefined;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setSettingsOpen(false);
      setSupportOpen(false);
    };
    window.addEventListener('keydown', closeOnEscape);
    (settingsOpen ? settingsCloseRef : supportCloseRef).current?.focus();
    return () => window.removeEventListener('keydown', closeOnEscape);
  }, [settingsOpen, supportOpen]);

  const submitTrip = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmedQuery = query.trim();
    if (trimmedQuery) navigate('/planner', { state: { query: trimmedQuery } });
  };

  const beginJourney = () => {
    searchRef.current?.focus();
    searchRef.current?.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'center' });
  };

  const talkToHuman = () => {
    const pilotHelp = document.querySelector<HTMLButtonElement>('.pilot-transparency__toggle');
    if (pilotHelp) {
      pilotHelp.click();
      return;
    }
    setSupportOpen(true);
  };

  return (
    <div className={`journey-page${quietSupport ? '' : ' journey-page--open-support'}`}>
      <section className="journey-hero" aria-labelledby="journey-title">
          <div className="journey-hero__media" aria-hidden="true">
            <img
              src={alpineLake}
              alt=""
              width={1600}
              height={1000}
              fetchPriority="high"
            />
            <div className="journey-hero__gradient" />
          </div>
          <div className="journey-hero__content">
            <button
              className="journey-settings-button"
              type="button"
              aria-label="Open journey preferences"
              onClick={() => setSettingsOpen(true)}
            >
              <Settings2 size={18} strokeWidth={1.4} aria-hidden="true" />
            </button>
            <span className="journey-eyebrow">Digital Concierge</span>
            <h1 id="journey-title">The Art of the Journey</h1>
            <form className="journey-search" onSubmit={submitTrip}>
              <label className="journey-sr-only" htmlFor="journey-query">Describe the trip you want to plan</label>
              <Compass className="journey-search__icon" size={22} strokeWidth={1.5} aria-hidden="true" />
              <input
                ref={searchRef}
                id="journey-query"
                name="query"
                type="text"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Where do you want to go?"
                autoComplete="off"
              />
              <button className="journey-search__submit" type="submit" aria-label="Plan Trip" disabled={!query.trim()}>
                <Send size={18} strokeWidth={1.7} aria-hidden="true" />
              </button>
            </form>
            <Link className="journey-filters" to="/#explore">
              <SlidersHorizontal size={13} strokeWidth={1.6} aria-hidden="true" />
              <span>[Filters]</span>
            </Link>
          </div>
      </section>

      <section className="journey-story" aria-label="The L'ÉVASION method">
          <div className="journey-story__line" aria-hidden="true" />
          <div className="journey-story__list">
            {story.map(({ title, copy, Icon }) => (
              <article className="journey-story__card" key={title}>
                <Icon className="journey-story__icon" size={25} strokeWidth={1.35} aria-hidden="true" />
                <h2>{title}</h2>
                <p>{copy}</p>
              </article>
            ))}
          </div>
      </section>

      <div className="journey-corridor-slot">
        <PrivateCorridor />
      </div>

      <section className="journey-gallery" aria-labelledby="visions-title">
          <div className="journey-gallery__inner">
            <h2 id="visions-title">Visions of Escape</h2>
            <div className="journey-gallery__grid">
              <figure>
                <img src={luxuryYacht} alt="A luxury yacht resting on calm water" width={900} height={1200} loading="lazy" />
              </figure>
              <figure className="journey-gallery__middle">
                <img src={coastalLandscape} alt="A quiet coastal landscape framed by the sea" width={900} height={1200} loading="lazy" />
              </figure>
              <figure>
                <img src={minimalistInterior} alt="A restrained, minimalist travel interior" width={900} height={1200} loading="lazy" />
              </figure>
            </div>
          </div>
      </section>

      <section className="journey-cta" aria-labelledby="legacy-title">
          <img className="journey-cta__image" src={blackSandBeach} alt="" width={1600} height={900} loading="lazy" aria-hidden="true" />
          <div className="journey-cta__veil" aria-hidden="true" />
          <div className="journey-cta__content">
            <h2 id="legacy-title">Your legacy is in the memories you curate.</h2>
            <div className="journey-cta__actions">
              <button className="journey-cta__primary" type="button" onClick={beginJourney}>Begin Your Curated Journey</button>
              <button className="journey-cta__secondary" type="button" onClick={talkToHuman}>
                <MessageCircle size={14} strokeWidth={1.5} aria-hidden="true" />
                Talk to a Human Concierge
              </button>
            </div>
          </div>
      </section>

      {settingsOpen && (
        <div className="journey-dialog-backdrop" onClick={() => setSettingsOpen(false)}>
          <section className="journey-dialog" role="dialog" aria-modal="true" aria-labelledby="journey-preferences-title" onClick={(event) => event.stopPropagation()}>
            <button ref={settingsCloseRef} className="journey-dialog__close" type="button" aria-label="Close journey preferences" onClick={() => setSettingsOpen(false)}><X size={19} aria-hidden="true" /></button>
            <span className="journey-eyebrow">Personalise the passage</span>
            <h2 id="journey-preferences-title">Journey preferences</h2>
            <label className="journey-dialog__check"><input type="checkbox" checked={reducedMotion} onChange={(event) => setReducedMotion(event.target.checked)} /> Reduce motion</label>
            <label className="journey-dialog__check"><input type="checkbox" checked={quietSupport} onChange={(event) => setQuietSupport(event.target.checked)} /> Keep support discreet</label>
            <p>These preferences stay in this session and do not contact a service or create a profile.</p>
            <button className="journey-dialog__done" type="button" onClick={() => setSettingsOpen(false)}>Save preferences</button>
          </section>
        </div>
      )}

      {supportOpen && (
        <div className="journey-dialog-backdrop" onClick={() => setSupportOpen(false)}>
          <section className="journey-dialog" role="dialog" aria-modal="true" aria-labelledby="journey-support-title" onClick={(event) => event.stopPropagation()}>
            <button ref={supportCloseRef} className="journey-dialog__close" type="button" aria-label="Close concierge support" onClick={() => setSupportOpen(false)}><X size={19} aria-hidden="true" /></button>
            <span className="journey-eyebrow">Human support</span>
            <h2 id="journey-support-title">A clear handoff matters.</h2>
            <p>This pilot does not staff a live concierge desk. For help, privacy questions, or an erasure request, please reply privately to the person who invited you. Share only the smallest useful detail—never a passport, payment detail, token, or raw itinerary.</p>
            <button className="journey-dialog__done" type="button" onClick={() => setSupportOpen(false)}>Understood</button>
          </section>
        </div>
      )}
    </div>
  );
}
