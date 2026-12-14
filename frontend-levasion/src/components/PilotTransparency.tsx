import { useEffect, useState } from 'react';
import { BOOKING_AUTH_TOKEN_CHANGED_EVENT, clearConfiguredAuthToken, hasConfiguredAuthToken } from '../lib/api';
import './PilotTransparency.css';

export default function PilotTransparency() {
  const [open, setOpen] = useState(false);
  const [invitePresent, setInvitePresent] = useState(() => hasConfiguredAuthToken());

  useEffect(() => {
    const refreshInvite = () => setInvitePresent(hasConfiguredAuthToken());
    window.addEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, refreshInvite);
    return () => window.removeEventListener(BOOKING_AUTH_TOKEN_CHANGED_EVENT, refreshInvite);
  }, []);

  function clearInvite() {
    clearConfiguredAuthToken();
    setInvitePresent(false);
  }

  return (
    <aside className="pilot-transparency" aria-label="Pilot privacy and help">
      <button
        type="button"
        className="pilot-transparency__toggle"
        aria-expanded={open}
        aria-controls="pilot-transparency-panel"
        onClick={() => setOpen((current) => !current)}
      >
        {open ? 'Close pilot information' : 'Free pilot · privacy & help'}
      </button>
      {open && (
        <div id="pilot-transparency-panel" className="pilot-transparency__panel">
          <div className="pilot-transparency__heading">
            <div>
              <p className="pilot-transparency__eyebrow">L’ÉVASION pilot</p>
              <h2>What happens when you try it</h2>
            </div>
            <button type="button" className="pilot-transparency__close" aria-label="Close pilot information" onClick={() => setOpen(false)}>×</button>
          </div>

          <div className="pilot-transparency__grid">
            <section>
              <h3>Free, exploratory access</h3>
              <p>This pilot is free. There is no payment flow, ticket sale, account, or passenger-ID collection in this experience. Please do not enter passport, contact, payment, or invite-token details in a trip request.</p>
            </section>
            <section>
              <h3>Searches and AI</h3>
              <p>A search can make a real flight-provider request. The planning assistant may run on local or cloud AI depending on the pilot configuration; that choice is not a promise that every request stays on this device.</p>
            </section>
            <section>
              <h3>Session and browser storage</h3>
              <p>A successful search’s request and response can remain visible in this tab while the Planner is open. Clear invite removes the browser token and resets provider-link state, but current flight results may remain visible. This does not delete service records, provider records, operational records, backups, or temporary app-session copies. The pilot avoids adding new detailed search-history records, but existing records and other runtime data are not automatically erased.</p>
              <div className="pilot-transparency__action-row">
                <span className="pilot-transparency__status">{invitePresent ? 'Invite stored in this browser.' : 'No invite stored in this browser.'}</span>
                <button type="button" className="pilot-transparency__clear" onClick={clearInvite} disabled={!invitePresent}>Clear invite</button>
              </div>
            </section>
            <section>
              <h3>Limited measurement</h3>
              <p>We collect limited aggregate event counts such as visit, search submitted, useful result, and provider opened. These events are designed to exclude your query, itinerary, booking URL, token, and passenger details. They are for operating the pilot, not advertising.</p>
            </section>
            <section>
              <h3>Prices and provider sites</h3>
              <p>Airlines and OTAs control the external page, price, availability, baggage rules, and final purchase terms. A fare shown here is a search result and may change. Opening a provider link leaves L’ÉVASION; review that site before acting.</p>
            </section>
            <section>
              <h3>Questions, support, or erasure</h3>
              <p>Reply privately to the person who invited you. Include the smallest useful detail, such as the approximate date or browser, and do not send raw itineraries, tokens, or contact lists. Ask them to route an erasure request to the pilot owner; because retention is still being verified, we will confirm what can be removed rather than guess.</p>
            </section>
          </div>
          <p className="pilot-transparency__note">This is a small learning pilot, not a booking guarantee or a promise of availability. If anything is unclear, pause and ask your inviter before sharing more information.</p>
        </div>
      )}
    </aside>
  );
}
