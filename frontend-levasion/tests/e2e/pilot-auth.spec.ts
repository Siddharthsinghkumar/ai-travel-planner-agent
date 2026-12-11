import { expect, test, type Page, type Route } from '@playwright/test';

const APP_ORIGIN = 'http://127.0.0.1:5174';
const API_ORIGIN = 'http://127.0.0.1:8010';
const INVITE_TOKEN = 'fake-pilot-invite-token-not-real';
const QUERY = 'Find a synthetic flight DEL to FCO on 2027-04-12.';

const otherFlight = {
  airline: 'MockJet',
  flight_no: 'MJ 901',
  departure_time: '10:00',
  arrival_time: '16:20',
  price_inr: 31900,
  duration_min: 590,
  stops: 1,
  baggage: '1 cabin bag',
  date: '2027-04-12',
};

const selectedFlight = {
  airline: 'Synthetic Air',
  flight_no: 'SA 204',
  departure_time: '08:30',
  arrival_time: '14:10',
  price_inr: 28400,
  duration_min: 580,
  stops: 1,
  baggage: '1 cabin bag',
  date: '2027-04-12',
  booking_token: 'synthetic-booking-token-sa204',
};

const STREAM_BODY = [
  'data: Synthetic itinerary for your trip.\n\n',
  `data: [DONE_JSON]${JSON.stringify({
    best_flight: selectedFlight,
    all_flights: [otherFlight, selectedFlight],
    top_flights: [otherFlight, selectedFlight],
    llm_response: 'Synthetic itinerary for your trip.',
    result_status: 'success',
  })}\n\n`,
  'event: done\ndata: \n\n',
].join('');

type ResolveBody = {
  success?: boolean;
  best_flight?: { flight_no?: string };
  owner_principal_id?: string;
};

type GuardState = {
  asks: number;
  askBodies: unknown[];
  handoffs: Array<{ status: number; auth?: string; body: ResolveBody }>;
  external: string[];
  console: string[];
};

async function installGuard(page: Page): Promise<GuardState> {
  const state: GuardState = { asks: 0, askBodies: [], handoffs: [], external: [], console: [] };
  page.on('console', (message) => state.console.push(message.text()));

  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());

    if (url.origin === APP_ORIGIN) {
      await route.continue();
      return;
    }

    if (url.origin !== API_ORIGIN) {
      state.external.push(request.url());
      await route.abort();
      return;
    }

    if (request.method() === 'OPTIONS') {
      await route.continue();
      return;
    }

    if (url.pathname === '/analytics/event' && request.method() === 'POST') {
      await route.fulfill({ status: 204, body: '' });
      return;
    }

    if (url.pathname === '/ask' && request.method() === 'POST') {
      state.asks += 1;
      try {
        state.askBodies.push(request.postDataJSON());
      } catch {
        state.askBodies.push(null);
      }
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        headers: { 'cache-control': 'no-cache' },
        body: STREAM_BODY,
      });
      return;
    }

    if (url.pathname === '/booking/handoff/resolve' && request.method() === 'POST') {
      const headers = await request.allHeaders();
      const response = await route.fetch();
      state.handoffs.push({ status: response.status(), auth: headers.authorization, body: (await response.json()) as ResolveBody });
      await route.fulfill({ response });
      return;
    }

    state.external.push(request.url());
    await route.abort();
  });

  return state;
}

test('guest invite entry retries the same flight against the real auth route', async ({ page }) => {
  const state = await installGuard(page);

  await page.goto('/planner');
  await page.getByRole('textbox').first().fill(QUERY);
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();

  const selectedRow = page.getByTestId('flight-result').nth(1);
  await expect(selectedRow).toContainText('SA 204');
  await selectedRow.getByTestId('resolve-provider').click();

  await expect(selectedRow.getByRole('status')).toContainText(/invite token/i);
  await expect(selectedRow.getByTestId('provider-link')).toHaveCount(0);
  await expect(page.getByTestId('invite-token-input')).toBeVisible();

  await page.getByTestId('invite-token-input').fill(INVITE_TOKEN);
  await page.getByTestId('save-invite').click();

  const providerLink = selectedRow.getByTestId('provider-link');
  await expect(providerLink).toHaveAttribute('href', 'https://book.example.test/sa-204');
  await expect(page.getByTestId('clear-invite')).toBeVisible();

  expect(state.asks).toBe(1);
  expect(state.askBodies).toEqual([{ user_query: QUERY }]);
  expect(state.handoffs).toHaveLength(2);
  expect(state.handoffs[0].status).toBe(401);
  expect(state.handoffs[0].auth).toBeUndefined();
  expect(state.handoffs[1].status).toBe(200);
  expect(state.handoffs[1].auth).toBe(`Bearer ${INVITE_TOKEN}`);
  expect(state.handoffs[1].body.success).toBe(true);
  expect(state.handoffs[1].body.best_flight?.flight_no).toBe('SA 204');
  expect(state.handoffs[1].body.owner_principal_id).toBe('invited_traveler');
  expect(page.url()).not.toContain(INVITE_TOKEN);
  expect(state.console.some((line) => line.includes(INVITE_TOKEN))).toBe(false);
  expect(state.external).toEqual([]);

  await page.getByTestId('clear-invite').click();
  await expect(selectedRow.getByTestId('provider-link')).toHaveCount(0);
  await expect(page.getByTestId('clear-invite')).toHaveCount(0);

  await selectedRow.getByTestId('resolve-provider').click();
  await expect(selectedRow.getByRole('status')).toContainText(/invite token/i);
  await expect(selectedRow.getByTestId('provider-link')).toHaveCount(0);

  expect(state.handoffs).toHaveLength(3);
  expect(state.handoffs[2].status).toBe(401);
  expect(state.handoffs[2].auth).toBeUndefined();
  expect(state.asks).toBe(1);
  expect(state.external).toEqual([]);
});
