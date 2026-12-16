import { useState } from 'react';
import {
  Bell,
  Check,
  ChevronDown,
  PlaneTakeoff,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import './PrivateCorridor.css';

type PreviewState = 'idle' | 'selected' | 'passed' | 'authorized';

/**
 * A local-only rendition of the Stitch "Your Private Corridor" preview.
 * It deliberately contains no provider links, fare requests, or booking calls.
 */
export default function PrivateCorridor() {
  const [previewState, setPreviewState] = useState<PreviewState>('idle');
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [noticeVisible, setNoticeVisible] = useState(true);

  const resetPreview = () => {
    setPreviewState('idle');
    setDetailsOpen(false);
  };

  return (
    <section className="private-corridor" aria-labelledby="private-corridor-title">
      <div className="private-corridor__inner">
        <header className="private-corridor__header">
          <p className="private-corridor__eyebrow">Interactive preview</p>
          <h2 id="private-corridor-title">Your Private Corridor</h2>
          <p className="private-corridor__disclaimer">
            Sample itinerary · No live fares or bookings are made here.
          </p>
        </header>

        <div className="private-corridor__stream" aria-label="Concierge activity">
          <span className="private-corridor__sparkle" aria-hidden="true">
            <Sparkles size={24} strokeWidth={1.5} />
          </span>
          <p className="private-corridor__stream-copy">
            Curating premium weekend ascents to Mumbai (BOM) from New York (JFK)
          </p>
          <span className="private-corridor__dots" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
        </div>

        <article className="private-corridor__card" aria-label="Sample Etihad Airways First itinerary">
          <div className="private-corridor__card-heading">
            <div className="private-corridor__provider">
              <PlaneTakeoff size={30} strokeWidth={1.35} aria-hidden="true" />
              <h3>Etihad Airways First</h3>
            </div>
            <span className="private-corridor__badge">Curators Choice</span>
          </div>

          <div className="private-corridor__route">
            <div className="private-corridor__airport">
              <strong>JFK</strong>
              <span>New York</span>
              <time dateTime="18:45">18:45</time>
            </div>
            <div className="private-corridor__route-line" aria-label="One stop in Abu Dhabi">
              <span className="private-corridor__line" aria-hidden="true" />
              <PlaneTakeoff size={18} strokeWidth={1.5} aria-hidden="true" />
              <small>14h 30m · 1 Stop (AUH)</small>
            </div>
            <div className="private-corridor__airport private-corridor__airport--arrival">
              <strong>BOM</strong>
              <span>Mumbai</span>
              <time dateTime="20:15">20:15<sup>+1</sup></time>
            </div>
          </div>

          <div className="private-corridor__fare">
            <span>First Class Suite</span>
            <strong>$14,250 <small>/ea</small></strong>
          </div>

          <div className="private-corridor__card-actions">
            <button
              type="button"
              className="private-corridor__details-button"
              aria-expanded={detailsOpen}
              aria-controls="private-corridor-details"
              onClick={() => setDetailsOpen((open) => !open)}
            >
              View Details
              <ChevronDown size={15} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="private-corridor__select-button"
              aria-pressed={previewState === 'selected' || previewState === 'authorized'}
              onClick={() => setPreviewState('selected')}
            >
              {previewState === 'selected' || previewState === 'authorized' ? (
                <Check size={15} aria-hidden="true" />
              ) : null}
              {previewState === 'selected' || previewState === 'authorized' ? 'Selected' : 'SELECT'}
            </button>
          </div>

          {detailsOpen && (
            <div className="private-corridor__details" id="private-corridor-details">
              <p><strong>Sample cabin:</strong> First Class Suite with a private space for the overnight crossing.</p>
              <p><strong>Preview route:</strong> JFK → AUH → BOM. Times and fare are illustrative only.</p>
            </div>
          )}
        </article>

        <div className="private-corridor__approval" aria-live="polite">
          <div className="private-corridor__approval-copy">
            <ShieldCheck size={25} strokeWidth={1.45} aria-hidden="true" />
            <p>
              {previewState === 'authorized'
                ? 'Example authorization recorded locally. No booking was made.'
                : previewState === 'passed'
                  ? 'Sample itinerary passed. Nothing was saved or sent.'
                  : 'Pending your final approval to secure this itinerary.'}
            </p>
          </div>
          <div className="private-corridor__approval-actions">
            <button
              type="button"
              className="private-corridor__pass-button"
              onClick={() => setPreviewState('passed')}
            >
              Pass
            </button>
            <button
              type="button"
              className="private-corridor__authorize-button"
              onClick={() => setPreviewState('authorized')}
            >
              <Check size={15} aria-hidden="true" />
              Authorize
            </button>
          </div>
        </div>

        {previewState !== 'idle' && (
          <div className="private-corridor__state-row">
            <span>
              {previewState === 'authorized'
                ? 'Interactive preview complete.'
                : previewState === 'passed'
                  ? 'You can revisit this sample at any time.'
                  : 'This selection is kept only in local component state.'}
            </span>
            <button type="button" onClick={resetPreview}>
              <RotateCcw size={14} aria-hidden="true" />
              {previewState === 'passed' ? 'Choose again' : 'Change sample'}
            </button>
          </div>
        )}

        {noticeVisible && (
          <aside className="private-corridor__notice" aria-label="Sample rate notice">
            <div className="private-corridor__notice-copy">
              <Bell size={25} strokeWidth={1.45} aria-hidden="true" />
              <div>
                <h3>Favorable adjustment detected.</h3>
                <p>The Mumbai itinerary is currently reflecting a 5% preferred rate in this demo.</p>
              </div>
            </div>
            <button type="button" onClick={() => setNoticeVisible(false)}>Acknowledge</button>
          </aside>
        )}
      </div>
    </section>
  );
}
