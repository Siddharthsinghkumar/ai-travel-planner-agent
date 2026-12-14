import { expect, test, type Page, type Route } from '@playwright/test';

const API_ORIGIN = 'http://127.0.0.1:8010';
const QUERY = 'Find a synthetic flight DEL to FCO on 2027-04-12.';
const TOKEN = 'fake-pilot-invite-token-not-real';
const flight = {
  airline: 'Synthetic Air', flight_no: 'SA 204', departure_time: '08:30', arrival_time: '14:10',
  price_inr: 28400, duration_min: 580, stops: 1, date: '2027-04-12', booking_token: 'sa204-token',
};

async function setup(page: Page, embeddedReady = false) {
  const readyFlight = embeddedReady ? { ...flight, handoff_url: 'https://book.example.test/embedded', booking_handoff: { status: 'booking_ready', provider: 'Embedded provider' } } : flight;
  const stream = `data: itinerary\n\ndata: [DONE_JSON]${JSON.stringify({
    best_flight: readyFlight, all_flights: [readyFlight], top_flights: [readyFlight], result_status: 'success',
  })}\n\nevent: done\ndata: \n\n`;
  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === 'http://127.0.0.1:5174' || request.method() === 'OPTIONS') return route.continue();
    if (url.origin !== API_ORIGIN) return route.abort();
    if (url.pathname === '/analytics/event') return route.fulfill({ status: 204, body: '' });
    if (url.pathname === '/ask') return route.fulfill({ status: 200, contentType: 'text/event-stream', body: stream });
    if (url.pathname === '/booking/handoff/resolve') {
      const headers = await request.allHeaders();
      if (headers.authorization !== `Bearer ${TOKEN}`) {
        return route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ detail: 'Authentication required' }) });
      }
      return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
        success: true, handoff_url: 'https://book.example.test/sa-204',
        booking_handoff: { status: 'booking_ready', provider: 'Synthetic provider' },
      }) });
    }
    return route.abort();
  });
}

async function generate(page: Page) {
  await page.goto('/planner');
  await page.getByRole('textbox').first().fill(QUERY);
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();
  const row = page.getByTestId('flight-result');
  await expect(row).toContainText('SA 204');
  return row;
}

test('provider lookup is keyboard reachable and announces auth status', async ({ page }) => {
  await setup(page);
  const row = await generate(page);
  const resolve = row.getByRole('button', { name: 'Find provider link' });
  await resolve.focus();
  await page.keyboard.press('Enter');

  const status = row.getByRole('status');
  await expect(status).toHaveAttribute('aria-live', 'polite');
  await expect(status).toHaveAttribute('aria-atomic', 'true');
  await expect(status).toContainText(/invite token/i);
  const input = page.getByTestId('invite-token-input');
  await expect(input).toBeFocused();
  await expect(input).toHaveAccessibleName('Pilot invite token');
});

test('ready booking link has an explicit new-tab accessible name and invite can be cleared', async ({ page }) => {
  await setup(page);
  const row = await generate(page);
  await row.getByRole('button', { name: 'Find provider link' }).click();
  await page.getByTestId('invite-token-input').fill(TOKEN);
  await page.getByRole('button', { name: 'Save invite and retry' }).click();

  const link = row.getByTestId('provider-link');
  await expect(link).toHaveAttribute('target', '_blank');
  await expect(link).toHaveAccessibleName(/opens in a new tab/i);
  await expect(link).toHaveAttribute('href', 'https://book.example.test/sa-204');

  const clear = page.getByTestId('clear-invite');
  await clear.focus();
  await page.keyboard.press('Enter');
  await expect(clear).toHaveCount(0);
  await expect(row.getByRole('button', { name: 'Find provider link' })).toBeVisible();
});

test('embedded ready link does not trigger lookup and resets after invite clear', async ({ page }) => {
  await page.addInitScript(({ token }) => window.localStorage.setItem('travelyst_auth_token', token), { token: TOKEN });
  await setup(page, true);
  const row = await generate(page);
  await expect(row.getByTestId('provider-link')).toHaveAttribute('href', 'https://book.example.test/embedded');
  await expect(row.getByTestId('resolve-provider')).toHaveCount(0);
  await page.getByTestId('clear-invite').click();
  await expect(row.getByTestId('provider-link')).toHaveCount(0);
  await expect(row.getByRole('button', { name: 'Find provider link' })).toBeVisible();
});
