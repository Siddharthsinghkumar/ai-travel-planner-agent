import { expect, test, type Page, type Route } from '@playwright/test';

const API_ORIGIN = 'http://127.0.0.1:8010';
const QUERY = 'Find a synthetic flight DEL to FCO on 2027-04-12.';

const plan = {
  best_flight: {
    airline: 'Synthetic Air', flight_no: 'SA 204', departure_time: '08:30', arrival_time: '14:10',
    price_inr: 28400, duration_min: 580, stops: 1, baggage: '1 cabin bag', date: '2027-04-12',
  },
  result_status: 'success',
};

function stream(payload: unknown) {
  return `data: [DONE_JSON]${JSON.stringify(payload)}\n\n`;
}

async function routeAsk(page: Page, responses: Array<{ status?: number; body: string; delayMs?: number }>) {
  const asks: unknown[] = [];
  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === 'http://127.0.0.1:5174') return route.continue();
    if (url.origin !== API_ORIGIN) return route.abort();
    if (url.pathname === '/analytics/event') return route.fulfill({ status: 204, body: '' });
    if (url.pathname !== '/ask' || request.method() !== 'POST') return route.abort();
    asks.push(request.postDataJSON());
    const response = responses[Math.min(asks.length - 1, responses.length - 1)];
    if (response.delayMs) await new Promise((resolve) => setTimeout(resolve, response.delayMs));
    return route.fulfill({
      status: response.status ?? 200,
      contentType: response.status && response.status !== 200 ? 'application/json' : 'text/event-stream',
      body: response.body,
    });
  });
  return asks;
}

test.describe('stream lifecycle resilience', () => {
  test('coalesces same-tick duplicate submits into one planning request', async ({ page }) => {
    const asks = await routeAsk(page, [{ body: stream(plan), delayMs: 150 }]);
    await page.goto('/planner');
    await page.getByRole('textbox').first().fill(QUERY);
    await page.locator('form').evaluate((form) => {
      form.requestSubmit();
      form.requestSubmit();
    });
    await expect(page.getByTestId('flight-result').first()).toBeVisible();
    expect(asks).toEqual([{ user_query: QUERY }]);
  });

  test('surfaces an SSE error when the server closes without DONE_JSON', async ({ page }) => {
    const asks = await routeAsk(page, [{ body: 'data: [ERROR] provider temporarily unavailable\n\n' }]);
    await page.goto('/planner');
    await page.getByRole('textbox').first().fill(QUERY);
    await page.getByRole('button', { name: 'Generate Itinerary' }).click();
    await expect(page.getByRole('alert')).toContainText('provider temporarily unavailable');
    expect(asks).toHaveLength(1);
  });

  test('ignores a late cancelled response before accepting the next search', async ({ page }) => {
    const asks = await routeAsk(page, [
      { body: stream({ ...plan, llm_response: 'stale result' }), delayMs: 250 },
      { body: stream({ ...plan, llm_response: 'new result' }) },
    ]);
    await page.goto('/planner');
    await page.getByRole('textbox').first().fill(QUERY);
    await page.getByRole('button', { name: 'Generate Itinerary' }).click();
    await expect(page.getByRole('button', { name: 'Stop' })).toBeVisible();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByRole('button', { name: 'Generate Itinerary' }).click();
    await expect(page.getByTestId('flight-result').first()).toBeVisible();
    await expect(page.getByText('new result')).toHaveCount(1);
    expect(asks).toHaveLength(2);
  });

  test('unmounting Planner aborts its stream without a follow-up request', async ({ page }) => {
    const asks = await routeAsk(page, [{ body: stream(plan), delayMs: 250 }]);
    await page.goto('/planner');
    await page.getByRole('textbox').first().fill(QUERY);
    await page.getByRole('button', { name: 'Generate Itinerary' }).click();
    await page.getByRole('link', { name: 'Explore' }).click();
    await expect(page).toHaveURL(/\/$/);
    await expect(page.getByRole('heading', { name: 'Where will you escape to?' })).toBeVisible();
    expect(asks).toHaveLength(1);
  });
});
