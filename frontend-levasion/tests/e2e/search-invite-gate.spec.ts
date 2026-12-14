import { expect, test, type Page, type Route } from '@playwright/test';

const API_ORIGIN = 'http://127.0.0.1:8010';
const QUERY = 'Find a synthetic flight DEL to FCO on 2027-04-12.';
const VALID_INVITE = 'fake-pilot-invite-token-not-real';

const plan = {
  best_flight: { airline: 'Synthetic Air', flight_no: 'SA 204', departure_time: '08:30', arrival_time: '14:10', price_inr: 28400, duration_min: 580, stops: 1, baggage: '1 cabin bag', date: '2027-04-12' },
  result_status: 'success',
  llm_response: 'Authorized synthetic itinerary.',
};

function stream(payload: unknown) {
  return `data: [DONE_JSON]${JSON.stringify(payload)}\n\n`;
}

test('invite denial -> invalid replacement -> same-query retry -> clear removes access', async ({ page }) => {
  const requests: Array<{ body: unknown; authorization?: string }> = [];
  let askNumber = 0;
  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === 'http://127.0.0.1:5174') return route.continue();
    if (url.origin !== API_ORIGIN) return route.abort();
    if (url.pathname === '/analytics/event') return route.fulfill({ status: 204, body: '' });
    if (url.pathname !== '/ask' || request.method() !== 'POST') return route.abort();
    askNumber += 1;
    requests.push({ body: request.postDataJSON(), authorization: (await request.allHeaders()).authorization });
    if (askNumber === 1 || askNumber === 2 || askNumber === 4) {
      const code = askNumber === 2 ? 'invalid_invite' : 'invite_required';
      return route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ detail: { error: code, message: code } }) });
    }
    return route.fulfill({ status: 200, contentType: 'text/event-stream', body: stream(plan) });
  });

  await page.goto('/planner');
  await page.getByRole('textbox', { name: 'Your trip request' }).fill(QUERY);
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();
  await expect(page.getByRole('heading', { name: 'Pilot invite required' })).toBeVisible();
  expect(requests[0]).toEqual({ body: { user_query: QUERY }, authorization: undefined });

  await page.getByRole('textbox', { name: 'Pilot invite' }).fill('expired-invite');
  await page.getByRole('button', { name: 'Retry search' }).click();
  await expect(page.getByText(/invalid or expired/i)).toBeVisible();
  expect(requests[1]).toEqual({ body: { user_query: QUERY }, authorization: 'Bearer expired-invite' });

  await page.getByRole('textbox', { name: 'Pilot invite' }).fill(VALID_INVITE);
  await page.getByRole('button', { name: 'Retry search' }).click();
  await expect(page.getByText('Authorized synthetic itinerary.')).toBeVisible();
  expect(requests[2]).toEqual({ body: { user_query: QUERY }, authorization: `Bearer ${VALID_INVITE}` });
  await expect(page).not.toHaveURL(new RegExp(VALID_INVITE));

  await page.getByRole('button', { name: 'Free pilot · privacy & help' }).click();
  await page.getByLabel('Pilot privacy and help').getByRole('button', { name: 'Clear invite' }).click();
  await expect(page.getByText('Pilot invite required')).toHaveCount(0);
  await expect(page.getByText('Authorized synthetic itinerary.')).toBeVisible();
  await page.getByRole('textbox', { name: 'Your trip request' }).fill('A second search after clearing');
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();
  await expect(page.getByRole('heading', { name: 'Pilot invite required' })).toBeVisible();
  expect(requests[3]).toEqual({ body: { user_query: 'A second search after clearing' }, authorization: undefined });
});
