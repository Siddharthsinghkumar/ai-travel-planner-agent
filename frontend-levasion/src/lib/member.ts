import { postJson, getJson, putJson, deleteJson } from './api';
import type { Flight, MemberItinerary, MemberPreferences, MemberTravelStyle, SavedItinerarySegment, TripPlan } from './types';

export const MEMBER_TRAVEL_STYLES: MemberTravelStyle[] = [
  'Minimalist Brutalism',
  'Alpine Sanctuary',
  'Desert Isolation',
];

export type SavedItineraryPayload = {
  title: string;
  origin?: string;
  destination?: string;
  start_date?: string;
  end_date?: string;
  notes?: string;
  segments: SavedItinerarySegment[];
};

export function loadMemberPreferences(signal?: AbortSignal) {
  return getJson<MemberPreferences>('/me/preferences', { signal });
}

export function saveMemberPreferences(payload: { display_name: string | null; travel_style: MemberTravelStyle | null }, signal?: AbortSignal) {
  return putJson<MemberPreferences>('/me/preferences', payload, { signal });
}

export function loadMemberItineraries(signal?: AbortSignal) {
  return getJson<MemberItinerary[]>('/me/itineraries', { signal });
}

export function saveMemberItinerary(payload: SavedItineraryPayload, signal?: AbortSignal) {
  return postJson<MemberItinerary>('/me/itineraries', payload, { signal });
}

export function deleteMemberItinerary(id: number, signal?: AbortSignal) {
  return deleteJson(`/me/itineraries/${encodeURIComponent(String(id))}`, { signal });
}

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' ? value as Record<string, unknown> : {};
}

function routeContext(plan: TripPlan, query: string) {
  const debug = record(plan.debug_info);
  const intent = record(debug.intent);
  const labels = record(debug.route_labels);
  const routeMatch = query.match(/\b([A-Z]{3})\s*(?:to|[-→])\s*([A-Z]{3})\b/i);
  const origin = String(intent.origin_iata || labels.origin_iata || routeMatch?.[1] || '').trim().toUpperCase();
  const destination = String(intent.destination_iata || labels.destination_iata || routeMatch?.[2] || '').trim().toUpperCase();
  const dateMatch = query.match(/\b(20\d{2}-\d{2}-\d{2})\b/);
  const startDate = String(intent.date || (plan as TripPlan & { search_date?: string }).search_date || dateMatch?.[1] || '').trim();
  const endDate = String(intent.return_date || '').trim();
  return { origin: origin || undefined, destination: destination || undefined, startDate: startDate || undefined, endDate: endDate || undefined };
}

function flightKey(flight: Flight): string {
  return [flight.flight_no, flight.airline, flight.departure_time, flight.arrival_time, flight.date || '', flight.price_inr].join('|');
}

/** Return the same bounded, de-duplicated flight set shown by FlightResults. */
export function getPlanFlights(plan: TripPlan): Flight[] {
  const debug = record(plan.debug_info);
  const candidates = [
    ...(plan.all_flights || []),
    ...(plan.top_flights || []),
    ...(Array.isArray(debug.all_flights) ? debug.all_flights as Flight[] : []),
    ...(Array.isArray(debug.top_flights) ? debug.top_flights as Flight[] : []),
    ...(plan.best_flight ? [plan.best_flight] : []),
  ];
  const seen = new Set<string>();
  return candidates.filter((flight) => {
    const key = flightKey(flight);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function compactFlight(flight: Flight, route: ReturnType<typeof routeContext>): SavedItinerarySegment {
  const price = Number(flight.price_inr);
  const stops = Number(flight.stops);
  return {
    date: flight.date || route.startDate,
    flight_no: flight.flight_no,
    airline: flight.airline,
    departure_time: flight.departure_time,
    arrival_time: flight.arrival_time,
    origin: route.origin,
    destination: route.destination,
    cabin: flight.travel_class,
    duration: flight.duration_min > 0 ? `${flight.duration_min} min` : undefined,
    price_inr: Number.isFinite(price) ? price : undefined,
    currency: Number.isFinite(price) ? 'INR' : undefined,
    stops: Number.isInteger(stops) && stops >= 0 ? stops : undefined,
  };
}

/** Convert a plan into the deliberately small server persistence shape. */
export function buildSavedItinerary(query: string, plan: TripPlan): SavedItineraryPayload {
  const submitted = query.trim();
  if (!submitted) throw new Error('Enter a trip request before saving it.');
  if (/(?:https?:\/\/|www\.)/i.test(submitted)) {
    throw new Error('Requests containing links cannot be saved. Remove the link and try again.');
  }
  const route = routeContext(plan, submitted);
  const segments = getPlanFlights(plan).slice(0, 12).map((flight) => compactFlight(flight, route));
  const title = submitted.length > 160 ? `${submitted.slice(0, 157).trimEnd()}…` : submitted;
  return {
    title,
    origin: route.origin,
    destination: route.destination,
    start_date: route.startDate,
    end_date: route.endDate,
    notes: submitted.slice(0, 2000),
    segments,
  };
}
