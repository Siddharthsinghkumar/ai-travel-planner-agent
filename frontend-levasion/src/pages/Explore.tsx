import { useCallback, useEffect, useRef, useState, type FormEvent, type RefObject } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { ArrowRight, ChevronDown, SlidersHorizontal } from 'lucide-react';
import amalfi from '../assets/stitch/amalfi-coast-dusk.jpg';
import bhutan from '../assets/stitch/paro-taktsang-mist.jpg';
import './Explore.css';

type FilterKey = 'climate' | 'aesthetic' | 'activity';
const options: Record<FilterKey, string[]> = { climate: ['Warm', 'Temperate', 'Alpine'], aesthetic: ['Quiet luxury', 'Architectural', 'Wild & elemental'], activity: ['Slow travel', 'Cultural immersion', 'Restoration'] };
const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

function useOverlayKeyboard(open: boolean, dialogRef: RefObject<HTMLElement | null>, onClose: () => void, returnRef: RefObject<HTMLElement | null>) {
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const returnElement = returnRef.current;
    const dialog = dialogRef.current;
    const first = () => (dialog?.querySelector<HTMLElement>(FOCUSABLE) || dialog)?.focus();
    const frame = requestAnimationFrame(first);
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); onClose(); return; }
      if (event.key !== 'Tab' || !dialog) return;
      const focusable = [...dialog.querySelectorAll<HTMLElement>(FOCUSABLE)];
      if (!focusable.length) return;
      const firstFocusable = focusable[0]; const lastFocusable = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === firstFocusable) { event.preventDefault(); lastFocusable.focus(); }
      else if (!event.shiftKey && document.activeElement === lastFocusable) { event.preventDefault(); firstFocusable.focus(); }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => { cancelAnimationFrame(frame); document.removeEventListener('keydown', onKeyDown); requestAnimationFrame(() => (returnElement || previous)?.focus()); };
  }, [dialogRef, onClose, open, returnRef]);
}

export default function Explore() {
  const navigate = useNavigate();
  const location = useLocation();
  const journalOpen = location.hash === '#journal';
  const input = useRef<HTMLInputElement>(null);
  const journalTrigger = useRef<HTMLButtonElement>(null);
  const journalDialog = useRef<HTMLElement>(null);
  const filterTrigger = useRef<HTMLButtonElement>(null);
  const filterDialog = useRef<HTMLElement>(null);
  const [query, setQuery] = useState('');
  const [active, setActive] = useState<FilterKey | null>(null);
  const [panel, setPanel] = useState(false);
  const [filters, setFilters] = useState<Record<FilterKey, string>>({ climate: '', aesthetic: '', activity: '' });
  const openJournal = useCallback(() => navigate({ pathname: '/', search: location.search, hash: '#journal' }), [location.search, navigate]);
  const closeJournal = useCallback(() => navigate({ pathname: '/', search: location.search, hash: '#explore' }, { replace: true }), [location.search, navigate]);
  const closePanel = useCallback(() => setPanel(false), []);
  useOverlayKeyboard(journalOpen, journalDialog, closeJournal, journalTrigger);
  useOverlayKeyboard(panel, filterDialog, closePanel, filterTrigger);
  const planner = (value: string) => navigate('/planner', { state: { query: value } });
  const submit = (event: FormEvent) => { event.preventDefault(); if (query.trim()) planner(query.trim()); };
  const select = (value: string) => { setQuery(value); input.current?.focus(); document.getElementById('trip-planner')?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' }); };
  const setFilter = (key: FilterKey, value: string) => { setFilters((current) => ({ ...current, [key]: value })); setActive(null); };

  return <div className="explorer-page"><header className="explorer-hero"><div className="explorer-hero__copy"><span className="eyebrow">Curated by Intelligence</span><h1>Visions of<br /><em>Escape</em></h1></div></header><section id="explore-filters" className="filter-strip" aria-label="Destination filters"><span className="filter-strip__label">Filter By</span>{(Object.keys(options) as FilterKey[]).map((key) => <div className="filter-control" key={key}><button className={`filter-chip ${filters[key] ? 'is-selected' : ''}`} type="button" aria-expanded={active === key} onClick={() => setActive(active === key ? null : key)}>{filters[key] || key[0].toUpperCase() + key.slice(1)} <ChevronDown size={15} aria-hidden="true" /></button>{active === key && <div className="filter-menu">{options[key].map((value) => <button type="button" key={value} onClick={() => setFilter(key, value)}>{value}</button>)}<button type="button" onClick={() => setFilter(key, '')}>Clear</button></div>}</div>)}</section><div className="explorer-content"><section className="editorial-grid"><button className="destination-card" type="button" onClick={() => select('A restorative Amalfi Coast escape with sun-drenched terraces and slow days by the sea')}><span className="destination-card__image"><img src={amalfi} alt="Amalfi Coast villages glowing above the Mediterranean at dusk" /></span><span className="destination-card__hover">Explore Vision <ArrowRight size={16} aria-hidden="true" /></span><span className="destination-card__details"><span><strong>Amalfi Coast</strong><small>The Vertical Village</small></span><em>Coastal Retreat</em></span></button><aside className="curator-note"><i /><h2>Curator&apos;s Note</h2><p>Discover the gravity-defying architecture and sun-drenched terraces of Italy&apos;s most iconic coastline. An interplay of light, sea, and enduring stone.</p><button ref={journalTrigger} type="button" className="journal-link" onClick={openJournal}>Read Journal <ArrowRight size={16} aria-hidden="true" /></button></aside><p className="bhutan-intro">Ascend to a realm where time moves at the pace of monastic chants. A sanctuary of spiritual wealth and untouched alpine grandeur.</p><button className="destination-card destination-card--bhutan" type="button" onClick={() => select('A contemplative Bhutan journey to Paro Taktsang, with monastic calm and untouched alpine grandeur')}><span className="destination-card__image"><img src={bhutan} alt="Paro Taktsang monastery emerging from mist in Bhutan" /></span><span className="destination-card__hover">Explore Vision <ArrowRight size={16} aria-hidden="true" /></span><span className="destination-card__details"><span><strong>Bhutan</strong><small>The Last Shangri-La</small></span><em>Alpine Sanctuary</em></span></button></section><section id="trip-planner" className="trip-planner-prompt"><span className="eyebrow">Begin your own passage</span><h2>Where will your curiosity<br /><em>take you?</em></h2><form onSubmit={submit}><label htmlFor="trip-query">Describe the trip you want to plan</label><div><input ref={input} id="trip-query" name="trip-query" aria-label="Describe the trip you want to plan" autoComplete="off" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Tell us what you are drawn to..." /><button type="submit" disabled={!query.trim()}>Plan Trip <ArrowRight size={17} aria-hidden="true" /></button></div></form></section></div>{journalOpen && <div className="journal-dialog-backdrop" onClick={closeJournal}><article ref={journalDialog} className="journal-dialog" role="dialog" aria-modal="true" aria-labelledby="journal-title" aria-describedby="journal-description" tabIndex={-1} onClick={(event) => event.stopPropagation()}><button type="button" className="close" onClick={closeJournal} aria-label="Close journal">×</button><span className="eyebrow">The L’ÉVASION journal</span><h2 id="journal-title">The Vertical Village</h2><p id="journal-description">Discover the gravity-defying architecture and sun-drenched terraces of Italy’s most iconic coastline. An interplay of light, sea, and enduring stone, curated for a slower kind of arrival.</p></article></div>}<button ref={filterTrigger} className="luminous-filter" type="button" onClick={() => setPanel(true)}><SlidersHorizontal size={18} aria-hidden="true" /><span>Luminous Filter</span></button>{panel && <div className="filter-dialog-backdrop" onClick={closePanel}><section ref={filterDialog} className="filter-dialog" role="dialog" aria-modal="true" aria-labelledby="filter-title" tabIndex={-1} onClick={(event) => event.stopPropagation()}><button type="button" className="close" onClick={closePanel} aria-label="Close filters">×</button><span className="eyebrow">Refine the horizon</span><h2 id="filter-title">Luminous Filter</h2>{(Object.keys(options) as FilterKey[]).map((key) => <label key={key} htmlFor={`filter-${key}`}>{key}<select id={`filter-${key}`} name={`filter-${key}`} value={filters[key]} onChange={(event) => setFilters({ ...filters, [key]: event.target.value })}><option value="">Any</option>{options[key].map((value) => <option key={value}>{value}</option>)}</select></label>)}<button type="button" onClick={() => setFilters({ climate: '', aesthetic: '', activity: '' })}>Clear all</button><button type="button" onClick={closePanel}>Apply filters</button></section></div>}</div>;
}
