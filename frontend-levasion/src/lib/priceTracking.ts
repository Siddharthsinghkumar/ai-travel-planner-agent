import { getJson, postJson } from './api';
import type { BookingActionResponse, BookingRecord, PriceAlertListResponse, PriceTrackingStatus, PriceWatchListResponse } from './types';

export function loadPriceTrackingStatus(signal?: AbortSignal) {
  return getJson<PriceTrackingStatus>('/price-tracking/status', { signal });
}

export function loadPriceWatches(signal?: AbortSignal) {
  return getJson<PriceWatchListResponse>('/price-tracking/watches', { signal });
}

export function loadPriceAlerts(signal?: AbortSignal) {
  return getJson<PriceAlertListResponse>('/price-tracking/alerts', { signal });
}

export function loadOwnedBookings(signal?: AbortSignal) {
  return getJson<{ count: number; items: BookingRecord[] }>('/bookings?status=HELD&limit=100', { signal });
}

export function stopPriceWatch(id: number) {
  return postJson<{ watch_id: number; status: string }>(`/price-tracking/watches/${encodeURIComponent(String(id))}/stop`, {});
}

export function acknowledgePriceAlert(id: number) {
  return postJson<{ alert_id: number; acknowledged: boolean }>(`/price-tracking/alerts/${encodeURIComponent(String(id))}/ack`, {});
}

function flightRecord(booking: BookingRecord): Record<string, unknown> {
  return booking.flight && typeof booking.flight === 'object' ? booking.flight as Record<string, unknown> : {};
}

export function bookingTrackPricePayload(booking: BookingRecord): Record<string, unknown> | null {
  const flight = flightRecord(booking);
  const origin = String(flight.origin || flight.departure_iata || '').trim().toUpperCase();
  const destination = String(flight.destination || flight.arrival_iata || '').trim().toUpperCase();
  const departDate = String(flight.date || flight.travel_date || '').trim();
  const price = Number(flight.price_inr);
  if (!/^[A-Z]{3}$/.test(origin) || !/^[A-Z]{3}$/.test(destination) || !/^\d{4}-\d{2}-\d{2}$/.test(departDate) || !Number.isFinite(price) || price <= 0) return null;
  return { flight, origin, destination, depart_date: departDate, passengers: 1 };
}

export function createPriceWatchForBooking(booking: BookingRecord) {
  const payload = bookingTrackPricePayload(booking);
  if (!payload) throw new Error('This owned booking does not include enough fare data to start a watch.');
  return postJson<BookingActionResponse>('/booking/track-price', payload, { timeoutMs: 30000 });
}
