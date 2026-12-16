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
  test('keeps a cold-start stream open past the normal idle budget until its first chunk', async ({ page }) => {
    await page.addInitScript(({ coldStartPlan }) => {
      // Keep this browser fixture fast while preserving the timeout ordering:
      // the first-chunk budget is 120s, the post-chunk idle budget is 60s.
      const nativeSetTimeout = window.setTimeout.bind(window);
      window.setTimeout = ((handler: TimerHandler, timeout?: number, ...args: unknown[]) => {
        const scaled = timeout === 120_000 ? 25 : timeout === 60_000 ? 10 : timeout;
        return nativeSetTimeout(handler, scaled, ...args);
      }) as typeof window.setTimeout;
      const nativeFetch = window.fetch.bind(window);
      window.fetch = async (input, init) => {
        const requestUrl = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
        if (!requestUrl.includes('/ask?stream=true')) return nativeFetch(input, init);
        const encoder = new TextEncoder();
        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            nativeSetTimeout(() => controller.enqueue(encoder.encode('data: first chunk\n\n')), 15);
            nativeSetTimeout(() => controller.enqueue(encoder.encode(`data: [DONE_JSON]${coldStartPlan}\n\n`)), 20);
            nativeSetTimeout(() => controller.close(), 25);
          },
        });
        return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      };
    }, { coldStartPlan: JSON.stringify({ ...plan, llm_response: 'cold-start result' }) });
    await page.goto('/planner');
    await page.getByRole('textbox').first().fill(QUERY);
    await page.getByRole('button', { name: 'Generate Itinerary' }).click();
    await expect(page.getByTestId('flight-result').first()).toBeVisible();
    await expect(page.getByRole('alert')).toHaveCount(0);
  });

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
    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'Explore' }).click();
    await expect(page).toHaveURL(/\/#explore$/);
    await expect(page.getByRole('heading', { name: 'Visions of Escape' })).toBeVisible();
    expect(asks).toHaveLength(1);
  });
});
