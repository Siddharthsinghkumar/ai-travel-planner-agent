import { useEffect, useMemo, useState } from 'react';
import { acknowledgePriceAlert, bookingTrackPricePayload, createPriceWatchForBooking, loadOwnedBookings, loadPriceAlerts, loadPriceTrackingStatus, loadPriceWatches, stopPriceWatch } from '../lib/priceTracking';
import type { BookingRecord, PriceAlert, PriceTrackingStatus, PriceWatch } from '../lib/types';
import './price-watch-panel.css';

type Props = { enabled: boolean };

function money(value: number): string {
  return `₹${Number(value || 0).toLocaleString('en-IN')}`;
}

function bookingRoute(booking: BookingRecord): string {
  const flight = booking.flight && typeof booking.flight === 'object' ? booking.flight : {};
  const record = flight as Record<string, unknown>;
  const origin = String(record.origin || record.departure_iata || '').toUpperCase();
  const destination = String(record.destination || record.arrival_iata || '').toUpperCase();
  return origin && destination ? `${origin} → ${destination}` : 'Route details unavailable';
}

function errorMessage(cause: unknown): string {
  return cause instanceof Error && cause.message ? cause.message : 'Price tracking is temporarily unavailable.';
}

export default function PriceWatchPanel({ enabled }: Props) {
  const [status, setStatus] = useState<PriceTrackingStatus | null>(null);
  const [watches, setWatches] = useState<PriceWatch[]>([]);
  const [alerts, setAlerts] = useState<PriceAlert[]>([]);
  const [bookings, setBookings] = useState<BookingRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<number | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    if (!enabled) {
      return () => controller.abort();
    }
    void loadPriceTrackingStatus(controller.signal).then(async (nextStatus) => {
      if (controller.signal.aborted) return;
      setStatus(nextStatus);
      if (!nextStatus.enabled) return;
      const [watchResponse, alertResponse, bookingResponse] = await Promise.all([
        loadPriceWatches(controller.signal), loadPriceAlerts(controller.signal), loadOwnedBookings(controller.signal),
      ]);
      if (controller.signal.aborted) return;
      setWatches(watchResponse.items || []); setAlerts(alertResponse.items || []); setBookings(bookingResponse.items || []);
    }).catch((cause: unknown) => { if (!controller.signal.aborted) setError(errorMessage(cause)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [enabled]);

  const activeWatches = useMemo(() => watches.filter((watch) => watch.status === 'ACTIVE'), [watches]);
  const watchBookingIds = useMemo(() => new Set(activeWatches.map((watch) => watch.booking_id)), [activeWatches]);
  const eligibleBookings = useMemo(() => bookings.filter((booking) => !watchBookingIds.has(booking.id) && Boolean(bookingTrackPricePayload(booking))), [bookings, watchBookingIds]);

  const createWatch = async (booking: BookingRecord) => {
    if (busy !== null) return;
    setBusy(booking.id); setError(null); setMessage(null);
    try {
      const response = await createPriceWatchForBooking(booking);
      const watchId = response.tracking_state?.watch_id;
      if (watchId) {
        const refreshed = await loadPriceWatches();
        setWatches(refreshed.items || []);
        setMessage('Price tracking is active for this owned booking.');
      } else {
        setMessage('The booking was accepted, but durable watch persistence is unavailable right now.');
      }
    } catch (cause) { setError(errorMessage(cause)); } finally { setBusy(null); }
  };

  const stopWatch = async (watch: PriceWatch) => {
    if (busy !== null) return;
    setBusy(watch.id); setError(null);
    try { await stopPriceWatch(watch.id); setWatches((current) => current.map((item) => item.id === watch.id ? { ...item, status: 'STOPPED' } : item)); setMessage('Price watch stopped.'); }
    catch (cause) { setError(errorMessage(cause)); } finally { setBusy(null); }
  };

  const acknowledge = async (alert: PriceAlert) => {
    if (busy !== null) return;
    setBusy(alert.alert_id); setError(null);
    try { await acknowledgePriceAlert(alert.alert_id); setAlerts((current) => current.filter((item) => item.alert_id !== alert.alert_id)); }
    catch (cause) { setError(errorMessage(cause)); } finally { setBusy(null); }
  };

  if (!enabled) return null;
  return <section className="price-watch-panel profile-page__section" aria-labelledby="price-watch-title">
    <header className="profile-page__section-head"><div><span className="profile-page__eyebrow">Quiet fare watch</span><h2 id="price-watch-title">Price alerts</h2></div><span className="profile-page__count">{activeWatches.length} active</span></header>
    {loading && <p className="price-watch-panel__status" role="status">Checking your fare watches…</p>}
    {!loading && status && !status.enabled && <div className="price-watch-panel__notice"><h3>Tracking is paused</h3><p>This pilot environment has disabled price monitoring. Your owned bookings remain untouched; no watch will be created.</p></div>}
    {!loading && status?.enabled && <>
      {error && <p className="price-watch-panel__status price-watch-panel__status--error" role="alert">{error}</p>}
      {message && <p className="price-watch-panel__status" role="status">{message}</p>}
      {alerts.length > 0 && <div className="price-watch-panel__alerts" aria-label="Unacknowledged price drops">{alerts.map((alert) => <article className="price-watch-panel__alert" key={alert.alert_id}><div><span className="price-watch-panel__eyebrow">Fare dropped {Number(alert.drop_pct).toFixed(1)}%</span><h3>{alert.origin} → {alert.destination}</h3><p>{alert.travel_date} · {money(alert.held_price_inr)} → <strong>{money(alert.new_price_inr)}</strong></p></div><button type="button" disabled={busy !== null} onClick={() => void acknowledge(alert)}>Acknowledge</button></article>)}</div>}
      <div className="price-watch-panel__list">{activeWatches.length === 0 ? <p className="price-watch-panel__empty">No active watches yet. Start one from an eligible owned booking below.</p> : activeWatches.map((watch) => <article className="price-watch-panel__watch" key={watch.id}><div><span className="price-watch-panel__eyebrow">Active watch</span><h3>{watch.origin} → {watch.destination}</h3><p>{watch.travel_date} · baseline {money(watch.baseline_price)} · alerts at {watch.threshold_pct}% drop</p></div><button type="button" disabled={busy !== null} onClick={() => void stopWatch(watch)}>{busy === watch.id ? 'Stopping…' : 'Stop watch'}</button></article>)}</div>
      {eligibleBookings.length > 0 && <div className="price-watch-panel__eligible"><h3>Watch an owned booking</h3><p>Only held bookings with a route, date, and INR fare can be monitored.</p>{eligibleBookings.map((booking) => <div className="price-watch-panel__booking" key={booking.id}><div><strong>{bookingRoute(booking)}</strong><span>Owned booking #{booking.id}</span></div><button type="button" disabled={busy !== null} onClick={() => void createWatch(booking)}>{busy === booking.id ? 'Starting…' : 'Track this fare'}</button></div>)}</div>}
    </>}
  </section>;
}
