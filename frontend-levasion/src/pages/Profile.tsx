import { useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, SlidersHorizontal } from 'lucide-react';
import minimalist from '../assets/stitch/minimalist-brutalism.jpg';
import alpine from '../assets/stitch/alpine-sanctuary.jpg';
import desert from '../assets/stitch/desert-isolation.jpg';
import './profile.css';

const preferences = ['Minimalist Brutalism', 'Alpine Sanctuary', 'Desert Isolation'];

export default function Profile() {
  const [refining, setRefining] = useState(false);
  const [selected, setSelected] = useState('Minimalist Brutalism');
  return (
    <div className="profile-page">
      <div className="profile-page__main">
        <header className="profile-page__intro"><span className="profile-page__eyebrow">Member Atelier</span><span className="profile-page__eyebrow">Sample profile</span><h1>Welcome, Alexander</h1><p>Your private sanctuary for curating and reviewing upcoming global experiences.</p></header>
        <section className="profile-page__section" id="aesthetic-profile">
          <header className="profile-page__section-head"><h2>Aesthetic Profile</h2><button type="button" className="profile-page__refine" onClick={() => setRefining((value) => !value)} aria-expanded={refining}>Refine <SlidersHorizontal size={15} aria-hidden="true" /></button></header>
          {refining && <div className="profile-page__preferences" role="group" aria-label="Aesthetic preference">{preferences.map((preference) => <button key={preference} type="button" className={selected === preference ? 'is-selected' : ''} onClick={() => setSelected(preference)}>{preference}</button>)}</div>}
          <div className="profile-page__grid">
            <button type="button" className="profile-card profile-card--feature" onClick={() => setSelected('Minimalist Brutalism')}><img src={minimalist} alt="Generative installation in a minimalist gallery" /><span className="profile-card__shade" /><span className="profile-card__copy"><small>Primary Tendency</small><strong>Minimalist Brutalism</strong></span></button>
            <div className="profile-page__stack"><button type="button" className="profile-card" onClick={() => setSelected('Alpine Sanctuary')}><img src={alpine} alt="Alpine sanctuary at twilight" /><span className="profile-card__shade" /><strong>Alpine Sanctuary</strong></button><button type="button" className="profile-card" onClick={() => setSelected('Desert Isolation')}><img src={desert} alt="Desert isolation at golden hour" /><span className="profile-card__shade" /><strong>Desert Isolation</strong></button></div>
          </div>
          <p className="profile-page__selection" aria-live="polite">Current preference: <strong>{selected}</strong></p>
        </section>
        <section className="profile-page__next" id="journeys"><div><span className="profile-page__eyebrow">Continue curating</span><h2>Shape the next chapter.</h2></div><Link to="/planner" className="profile-page__cta">Open Planner <ArrowRight size={16} aria-hidden="true" /></Link><Link to="/checkout" className="profile-page__preview">View sample itinerary preview</Link></section>
      </div>
    </div>
  );
}
