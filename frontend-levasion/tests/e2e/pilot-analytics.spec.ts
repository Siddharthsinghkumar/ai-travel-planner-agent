import { expect, test, type Page, type Route } from '@playwright/test';

const APP_ORIGIN = 'http://127.0.0.1:5174';
const API_ORIGIN = 'http://127.0.0.1:8010';
const QUERY = 'Find a synthetic flight DEL to FCO on 2027-04-12.';

const readyFlight = {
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
  handoff_url: 'https://book.example.test/synthetic-air/204',
  booking_handoff: {
    url: 'https://book.example.test/synthetic-air/204',
    source: 'synthetic_provider',
    status: 'booking_ready',
    provider: 'Synthetic Air',
  },
};

const STREAM_BODY = [
  'data: Synthetic itinerary for your trip.\n\n',
  `data: [DONE_JSON]${JSON.stringify({
    best_flight: readyFlight,
    all_flights: [readyFlight],
    top_flights: [readyFlight],
    llm_response: 'Synthetic itinerary for your trip.',
    result_status: 'success',
  })}\n\n`,
  'event: done\ndata: \n\n',
].join('');

type CapturedEvent = { body: { event?: string }; authorization?: string };

async function installAnalyticsGuard(page: Page): Promise<CapturedEvent[]> {
  const events: CapturedEvent[] = [];
  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());

    if (url.origin === APP_ORIGIN) {
      await route.continue();
      return;
    }
    if (url.origin !== API_ORIGIN) {
      await route.abort();
      return;
    }
    if (url.pathname === '/analytics/event' && request.method() === 'POST') {
      const headers = await request.allHeaders();
      events.push({
        body: request.postDataJSON() as { event?: string },
        authorization: headers.authorization,
      });
      await route.fulfill({ status: 204, body: '' });
      return;
    }
    if (url.pathname === '/ask' && request.method() === 'POST') {
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        headers: { 'cache-control': 'no-cache' },
        body: STREAM_BODY,
      });
      return;
    }
    await route.abort();
  });
  return events;
}

test('anonymous pilot events fire once and carry only the event name', async ({ page }) => {
  const events = await installAnalyticsGuard(page);

  await page.goto('/planner');
  await expect(page.getByRole('heading', { name: 'Planner Workspace' })).toBeAttached();

  await page.getByRole('textbox').first().fill(QUERY);
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();
  await expect(page.getByTestId('flight-result').first()).toBeVisible();

  const providerLink = page.getByTestId('provider-link');
  await expect(providerLink).toBeVisible();
  const popupPromise = page.waitForEvent('popup').catch(() => null);
  await providerLink.click({ noWaitAfter: true });
  const popup = await popupPromise;
  if (popup) await popup.close();

  await expect.poll(() => events.length, { timeout: 10000 }).toBeGreaterThanOrEqual(4);
  const names = events.map((event) => event.body.event);
  for (const name of ['visit', 'search_submitted', 'useful_result', 'provider_open']) {
    expect(names.filter((value) => value === name)).toHaveLength(1);
  }

  for (const event of events) {
    expect(Object.keys(event.body)).toEqual(['event']);
    expect(event.authorization).toBeUndefined();
    const serialized = JSON.stringify(event.body);
    expect(serialized).not.toContain(QUERY);
    expect(serialized).not.toContain('book.example.test');
  }
});
