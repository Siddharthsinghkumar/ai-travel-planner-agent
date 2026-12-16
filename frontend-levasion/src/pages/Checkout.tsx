import { Link } from 'react-router-dom';
import { ArrowLeft, ArrowRight, BedDouble, Check, Plane, ShieldCheck } from 'lucide-react';
import clouds from '../assets/stitch/checkout-sunset-clouds.jpg';
import hotel from '../assets/stitch/checkout-paris-hotel.jpg';
import trunk from '../assets/stitch/checkout-leather-trunk.jpg';
import './checkout.css';

export default function Checkout() {
  return <div className="checkout-page">
    <div className="checkout-page__main">
      <div className="checkout-page__flow">
        <div className="checkout-page__steps"><span>Identity</span><span>Itinerary</span><strong>Authorization</strong></div>
        <div className="checkout-page__progress"><span /></div>
        <Link to="/planner" className="checkout-page__back"><ArrowLeft size={15} /> Return to planner</Link>
        <header className="checkout-page__intro"><span className="checkout-page__eyebrow">Sample itinerary preview</span><h1>Final Authorization</h1><p>Review your curated journey details. This preview does not place reservations, collect identity documents, or hold funds.</p></header>
        <section className="checkout-page__panel">
          <h2>Identity Verification</h2>
          <div className="checkout-page__preview-box"><ShieldCheck size={32} /><h3>Authorization preview only</h3><p>Passport uploads and legal identity fields are disabled in this pilot.</p><button type="button" disabled>Select File</button></div>
          <div className="checkout-page__fields"><label>Legal First Name<input disabled placeholder="Preview disabled" /></label><label>Legal Last Name<input disabled placeholder="Preview disabled" /></label></div>
          <div className="checkout-page__trust"><span><ShieldCheck size={17} /> Privacy-first pilot</span><span><Check size={17} /> No payment collected</span></div>
        </section>
        <div className="checkout-page__action"><button type="button" disabled><span>Example only — authorization unavailable</span><ArrowRight size={18} /></button><p>Nothing is booked and no funds are held. Continue when you are ready to return to the planner.</p></div>
      </div>
      <aside className="checkout-page__summary"><h2>Itinerary Summary</h2><section><h3><Plane size={16} /> Outbound Flight</h3><div className="checkout-flight"><img src={clouds} alt="Sunset clouds from a plane window" /><div><strong>JFK</strong><small>New York · Oct 12, 08:00 AM</small></div><span>7h 30m · First Class</span><div><strong>CDG</strong><small>Paris · Oct 12, 09:30 PM</small></div></div></section><section><h3><BedDouble size={16} /> Accommodations</h3><div className="checkout-hotel"><img src={hotel} alt="Paris hotel interior" /><div><strong>Le Meurice, Paris</strong><small>Prestige Suite, City View</small><em>Oct 12 – Oct 18 (6 Nights)</em></div></div></section><div className="checkout-total"><span>Subtotal <b>$24,500</b></span><span>Concierge Fee <b>$2,450</b></span><strong>Total Investment <b>$26,950</b></strong></div><div className="checkout-editorial"><img src={trunk} alt="Vintage leather travel trunk" /><p>“The journey of a thousand miles begins with a single step.”</p></div></aside>
    </div>
  </div>;
}
