import { expect, test, type Page, type Route } from '@playwright/test';

const API_ORIGIN = 'http://127.0.0.1:8010';
const INITIAL_QUERY = 'Find a synthetic flight DEL to FCO on 2027-04-12.';
const EDITED_QUERY = 'Find a synthetic flight BOM to DXB on 2028-05-03 in premium economy.';

type FlightFixture = {
  airline: string;
  flight_no: string;
  departure_time: string;
  arrival_time: string;
  price_inr: number;
  duration_min: number;
  stops: number;
  baggage: string;
  handoff_url?: string;
  booking_token?: string;
  booking_handoff?: { url?: string; source?: string; status?: string; provider?: string };
};

const selectedFlight: FlightFixture = {
  airline: 'Synthetic Air',
  flight_no: 'SA 204',
  departure_time: '08:30',
  arrival_time: '14:10',
  price_inr: 28400,
  duration_min: 580,
  stops: 1,
  baggage: '1 cabin bag',
  booking_token: 'synthetic-booking-token-sa204',
};

const otherFlight: FlightFixture = {
  airline: 'MockJet',
  flight_no: 'MJ 901',
  departure_time: '10:00',
  arrival_time: '16:20',
  price_inr: 31900,
  duration_min: 590,
  stops: 1,
  baggage: '1 cabin bag',
  handoff_url: 'https://book.example.test/mockjet/901',
  booking_handoff: {
    url: 'https://book.example.test/mockjet/901',
    source: 'existing_provider_link',
    status: 'booking_ready',
    provider: 'MockJet',
  },
};

function legacyAskSse(payload: unknown, text = 'Synthetic trip options are ready.') {
  return [
    `data: ${text}\n\n`,
    `data: [DONE_JSON]${JSON.stringify(payload)}\n\n`,
    'event: done\ndata: \n\n',
  ].join('');
}

async function installNetworkGuard(
  page: Page,
  askPayload: unknown,
  options: { askStatus?: number; askPayload?: unknown; streamBody?: string; handoffStatus?: number; handoffPayload?: unknown } = {},
) {
  const unexpectedRequests: string[] = [];
  const apiRequests: Array<{ path: string; method: string; body: Record<string, unknown> }> = [];

  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());

    if (url.origin === 'http://127.0.0.1:5174') {
      await route.continue();
      return;
    }

    if (url.origin !== API_ORIGIN) {
      unexpectedRequests.push(request.url());
      await route.abort();
      return;
    }

    const path = `${url.pathname}${url.search}`;
    const method = request.method();
    let body: Record<string, unknown> = {};
    try {
      body = request.postDataJSON() as Record<string, unknown>;
    } catch {
      // GET requests and empty request bodies are recorded as an empty object.
    }
    apiRequests.push({ path, method, body });

    if (url.pathname === '/analytics/event' && method === 'POST') {
      await route.fulfill({ status: 204, body: '' });
      return;
    }

    if (url.pathname === '/v2/ask' && method === 'POST') {
      unexpectedRequests.push(request.url());
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: options.streamBody ?? legacyAskSse(askPayload),
      });
      return;
    }

    if (url.pathname === '/ask' && method === 'POST') {
      if (url.searchParams.get('stream') !== 'true') {
        unexpectedRequests.push(request.url());
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ detail: 'Unexpected non-stream fallback request.' }),
        });
        return;
      }
      if (options.askStatus && options.askStatus !== 200) {
        await route.fulfill({
          status: options.askStatus,
          contentType: 'application/json',
          headers: { 'Retry-After': '90' },
          body: JSON.stringify(options.askPayload ?? {}),
        });
      } else {
        await route.fulfill({
          status: 200,
          contentType: 'text/event-stream',
          headers: { 'cache-control': 'no-cache' },
          body: options.streamBody ?? legacyAskSse(askPayload),
        });
      }
      return;
    }

    if (url.pathname === '/booking/handoff/resolve' && method === 'POST') {
      if (options.handoffPayload !== undefined) {
        await route.fulfill({
          status: options.handoffStatus ?? 200,
          contentType: 'application/json',
          body: JSON.stringify(options.handoffPayload),
        });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          action: 'resolve_booking_handoff',
          success: true,
          handoff_url: 'https://book.example.test/synthetic-air/204',
          booking_handoff: {
            url: 'https://book.example.test/synthetic-air/204',
            source: 'synthetic_provider',
            status: 'booking_ready',
            provider: 'Synthetic Air',
          },
        }),
      });
      return;
    }

    unexpectedRequests.push(request.url());
    await route.abort();
  });

  return { apiRequests, unexpectedRequests };
}

async function requestPlan(page: Page, query: string) {
  await page.getByRole('textbox').first().fill(query);
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();
  await expect(page.getByTestId('flight-result').first()).toBeVisible();
}

async function submitPlan(page: Page, query: string) {
  await page.getByRole('textbox').first().fill(query);
  await page.getByRole('button', { name: 'Generate Itinerary' }).click();
}

test.describe('L’ÉVASION pilot flow (mocked legacy API)', () => {
  test('saves flights supplied only through debug_info using the compact member shape', async ({ page }) => {
    const debugFlight: FlightFixture & { date: string; travel_class: string } = {
      ...selectedFlight,
      flight_no: 'DBG 204',
      airline: 'Debug Air',
      date: '2027-04-12',
      travel_class: 'Premium economy',
    };
    let savedPayload: Record<string, unknown> | null = null;
    await page.addInitScript(() => window.localStorage.setItem('travelyst_auth_token', 'test-member-token'));
    await installNetworkGuard(page, {
      debug_info: {
        intent: { origin_iata: 'DEL', destination_iata: 'FCO', date: '2027-04-12', return_date: '2027-04-20' },
        all_flights: [debugFlight],
        top_flights: [debugFlight],
      },
      result_status: 'success',
    });
    await page.route('**/me/itineraries', async (route) => {
      if (route.request().method() !== 'POST') return route.continue();
      savedPayload = route.request().postDataJSON() as Record<string, unknown>;
      await route.fulfill({ status: 201, contentType: 'application/json', body: JSON.stringify({
        id: 42,
        principal_id: 'invited_traveler',
        ...savedPayload,
        created_at: '2026-12-26T00:00:00Z',
        updated_at: '2026-12-26T00:00:00Z',
      }) });
    });

    await page.goto('/planner');
    await page.getByRole('textbox').first().fill(INITIAL_QUERY);
    await page.getByRole('button', { name: 'Generate Itinerary' }).click({ force: true });
    await expect(page.getByTestId('flight-result')).toContainText('DBG 204');
    await page.getByTestId('save-itinerary').click();
    await expect(page.getByRole('status')).toContainText('Journey saved');

    expect(savedPayload).toEqual({
      title: INITIAL_QUERY,
      origin: 'DEL',
      destination: 'FCO',
      start_date: '2027-04-12',
      end_date: '2027-04-20',
      notes: INITIAL_QUERY,
      segments: [{
        date: '2027-04-12',
        flight_no: 'DBG 204',
        airline: 'Debug Air',
        departure_time: '08:30',
        arrival_time: '14:10',
        origin: 'DEL',
        destination: 'FCO',
        cabin: 'Premium economy',
        duration: '580 min',
        price_inr: 28400,
        currency: 'INR',
        stops: 1,
      }],
    });
  });

  test('carries and edits the query, shows flight data, and resolves the selected row', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      best_flight: selectedFlight,
      all_flights: [otherFlight, selectedFlight],
      top_flights: [otherFlight, selectedFlight],
      llm_response: 'Synthetic itinerary for your trip.',
      result_status: 'success',
    });

    await page.goto('/#explore');
    await page.getByRole('textbox').first().fill(INITIAL_QUERY);
    await page.getByText('Plan Trip', { exact: true }).click();
    await expect(page).toHaveURL(/\/planner$/);
    const queryBox = page.getByRole('textbox').first();
    await expect(queryBox).toHaveValue(INITIAL_QUERY);

    await requestPlan(page, INITIAL_QUERY);
    // An unsaved edit must not change the search context used for these results.
    await queryBox.fill(EDITED_QUERY);
    const selectedRow = page.getByTestId('flight-result').nth(1);
    await expect(selectedRow).toContainText('SA 204');
    await expect(selectedRow).toContainText('₹28,400');

    const resolve = selectedRow.getByTestId('resolve-provider');
    await resolve.click();
    const providerLink = selectedRow.getByTestId('provider-link');
    await expect(providerLink).toHaveAttribute('href', 'https://book.example.test/synthetic-air/204');

    const handoff = apiRequests.filter(({ path, method }) => path === '/booking/handoff/resolve' && method === 'POST');
    expect(handoff).toHaveLength(1);
    expect(handoff[0].body).toEqual({
      flight: selectedFlight,
      origin: 'DEL',
      destination: 'FCO',
      depart_date: '2027-04-12',
      passengers: 1,
    });

    await requestPlan(page, EDITED_QUERY);
    const ask = apiRequests.filter(({ path, method }) => path.startsWith('/ask?') && method === 'POST');
    expect(ask.map(({ body }) => body)).toEqual([
      { user_query: INITIAL_QUERY },
      { user_query: EDITED_QUERY },
    ]);
    expect(unexpectedRequests).toEqual([]);
  });

  test('uses an already-ready provider link without another lookup', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      best_flight: otherFlight,
      all_flights: [otherFlight],
      top_flights: [otherFlight],
      result_status: 'success',
    });

    await page.goto('/planner');
    await requestPlan(page, INITIAL_QUERY);
    const row = page.getByTestId('flight-result').filter({ hasText: 'MJ 901' });
    await expect(row.getByTestId('resolve-provider')).toHaveCount(0);
    await expect(row.getByTestId('provider-link')).toHaveAttribute('href', 'https://book.example.test/mockjet/901');
    expect(apiRequests.filter(({ path }) => path === '/booking/handoff/resolve')).toHaveLength(0);
    expect(unexpectedRequests).toEqual([]);
  });

  test('does not make unsafe ready metadata clickable', async ({ page }) => {
    const unsafeFlights = [
      { ...selectedFlight, flight_no: 'BAD 1', handoff_url: 'javascript:alert(1)', booking_handoff: { status: 'booking_ready' } },
      { ...selectedFlight, flight_no: 'BAD 2', handoff_url: 'http://127.0.0.1:8000/admin', booking_handoff: { status: 'booking_ready' } },
      { ...selectedFlight, flight_no: 'BAD 3', handoff_url: 'https://user:pass@book.example.test/checkout', booking_handoff: { status: 'booking_ready' } },
      { ...selectedFlight, flight_no: 'BAD 4', handoff_url: 'https://[::ffff:127.0.0.1]/admin', booking_handoff: { status: 'booking_ready' } },
    ];
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      all_flights: unsafeFlights,
      top_flights: unsafeFlights,
      result_status: 'success',
    });

    await page.goto('/planner');
    await requestPlan(page, INITIAL_QUERY);
    await expect(page.getByTestId('provider-link')).toHaveCount(0);
    await expect(page.getByTestId('resolve-provider')).toHaveCount(4);
    expect(apiRequests.filter(({ path }) => path === '/booking/handoff/resolve')).toHaveLength(0);
    expect(unexpectedRequests).toEqual([]);
  });

  for (const scenario of [
    {
      name: 'a structured failure',
      response: { error: 'Synthetic provider unavailable', result_status: 'error', failure_reason: 'provider_unavailable' },
      visibleMessage: 'flight provider is temporarily unavailable',
      noFlights: false,
    },
    {
      name: 'no matching flights',
      response: { result_status: 'degraded', failure_reason: 'no_flights', no_flights_reason: 'no_flights', all_flights: [], top_flights: [] },
      visibleMessage: 'No matching flights found',
      noFlights: true,
    },
  ]) {
    test(`does not offer provider success after ${scenario.name}`, async ({ page }) => {
      const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, scenario.response);
      await page.goto('/planner');
      await submitPlan(page, INITIAL_QUERY);

      if (scenario.noFlights) {
        await expect(page.getByRole('status')).toContainText(/No matching flights/i);
      } else {
        await expect(page.getByRole('alert')).toContainText(scenario.visibleMessage);
      }
      await expect(page.getByTestId('flight-result')).toHaveCount(0);
      await expect(page.getByTestId('provider-link')).toHaveCount(0);
      await expect(page.getByTestId('resolve-provider')).toHaveCount(0);
      expect(apiRequests.filter(({ path }) => path === '/booking/handoff/resolve')).toHaveLength(0);
      expect(unexpectedRequests).toEqual([]);
    });
  }

  test('does not retry a truncated stream or offer provider success', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      best_flight: selectedFlight,
      all_flights: [selectedFlight],
      result_status: 'success',
    }, { streamBody: 'data: Partial synthetic itinerary\n\nevent: done\ndata: \n\n' });

    await page.goto('/planner');
    await submitPlan(page, INITIAL_QUERY);
    await expect(page.getByRole('alert')).toBeVisible();
    await expect(page.getByTestId('flight-result')).toHaveCount(0);
    expect(apiRequests.filter(({ path, method }) => path.includes('/ask') && method === 'POST')).toHaveLength(1);
    expect(apiRequests.filter(({ path, method }) => path === '/booking/handoff/resolve' && method === 'POST')).toHaveLength(0);
    expect(unexpectedRequests).toEqual([]);
  });

  test('shows a denied provider lookup as a message without a provider link', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      best_flight: selectedFlight,
      all_flights: [otherFlight, selectedFlight],
      result_status: 'success',
    }, {
      handoffStatus: 403,
      handoffPayload: { success: false, message: 'Synthetic provider lookup denied.' },
    });

    await page.goto('/planner');
    await requestPlan(page, INITIAL_QUERY);
    const selectedRow = page.getByTestId('flight-result').nth(1);
    await selectedRow.getByTestId('resolve-provider').click();
    await expect(selectedRow.getByRole('status')).toBeVisible();
    await expect(selectedRow.getByTestId('provider-link')).toHaveCount(0);
    expect(apiRequests.filter(({ path }) => path === '/booking/handoff/resolve')).toHaveLength(1);
    expect(unexpectedRequests).toEqual([]);
  });

  test('shows a guest auth denial as a message without a provider link', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      best_flight: selectedFlight,
      all_flights: [otherFlight, selectedFlight],
      result_status: 'success',
    }, {
      handoffStatus: 401,
      handoffPayload: { detail: 'Authentication required for booking handoff resolution.' },
    });

    await page.goto('/planner');
    await requestPlan(page, INITIAL_QUERY);
    const selectedRow = page.getByTestId('flight-result').nth(1);
    await selectedRow.getByTestId('resolve-provider').click();
    await expect(selectedRow.getByRole('status')).toContainText(/invite token/i);
    await expect(selectedRow.getByTestId('provider-link')).toHaveCount(0);
    expect(apiRequests.filter(({ path }) => path === '/booking/handoff/resolve')).toHaveLength(1);
    expect(unexpectedRequests).toEqual([]);
  });

  test('explains an HTTP 429 planning allowance denial without raw allowance details', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {}, {
      askStatus: 429,
      askPayload: {
        error: 'pilot_provider_allowance_exceeded',
        failure_reason: 'pilot_provider_allowance_exceeded',
        allowance: { error: 'pilot_provider_allowance_exceeded', reset_at: '2099-01-02T03:04:05+00:00' },
      },
    });

    await page.goto('/planner');
    await submitPlan(page, INITIAL_QUERY);
    const alert = page.getByRole('alert');
    await expect(alert).toContainText('temporarily paused');
    await expect(alert).toContainText('2099');
    await expect(alert).not.toContainText('pilot_provider_allowance_exceeded');
    expect(apiRequests.filter(({ path, method }) => path.startsWith('/ask?') && method === 'POST')).toHaveLength(1);
    expect(unexpectedRequests).toEqual([]);
  });

  test('explains an SSE allowance denial from DONE_JSON and does not expose raw details', async ({ page }) => {
    const allowance = { error: 'traveler_provider_allowance_exceeded', reset_at: '2099-02-03T04:05:06+00:00' };
    const { unexpectedRequests } = await installNetworkGuard(page, {}, {
      streamBody: [
        'data: [ERROR] Traveler allowance reached for 2099: 2 of 2; reset 2099-02-03T04:05:06+00:00.\n\n',
        `data: [DONE_JSON]${JSON.stringify({ error: 'raw internal message', error_code: allowance.error, failure_reason: allowance.error, allowance })}\n\n`,
        'event: done\ndata: \n\n',
      ].join(''),
    });

    await page.goto('/planner');
    await submitPlan(page, INITIAL_QUERY);
    const alert = page.getByRole('alert');
    await expect(alert).toContainText('search allowance is temporarily used up');
    await expect(alert).toContainText('2099');
    await expect(alert).not.toContainText('raw internal message');
    await expect(alert).not.toContainText('Traveler allowance reached');
    expect(unexpectedRequests).toEqual([]);
  });

  test('does not expose secret-like provider configuration errors over HTTP or SSE', async ({ page }) => {
    const httpSecret = 'db.internal.example bearer synthetic-token-http-123';
    const { unexpectedRequests } = await installNetworkGuard(page, {}, {
      askStatus: 503,
      askPayload: { detail: `Could not connect to ${httpSecret}` },
    });

    await page.goto('/planner');
    await submitPlan(page, INITIAL_QUERY);
    const httpAlert = page.getByRole('alert');
    await expect(httpAlert).toContainText(/request failed|couldn't complete/i);
    await expect(httpAlert).not.toContainText(httpSecret);
    await expect(httpAlert).not.toContainText('Could not connect');
    expect(unexpectedRequests).toEqual([]);

    const sseSecret = `synthetic-sse-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    await page.reload();
    await page.route(`${API_ORIGIN}/ask?stream=true`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: `data: [ERROR] No keys configured for service: ${sseSecret}\n\n`,
      });
    });
    await submitPlan(page, INITIAL_QUERY);
    const sseAlert = page.getByRole('alert');
    await expect(sseAlert).toContainText(/planning service failed|couldn't complete/i);
    await expect(sseAlert).not.toContainText(sseSecret);
    await expect(sseAlert).not.toContainText('No keys configured');
  });

  test('explains a booking allowance denial without offering a stale provider link', async ({ page }) => {
    const { apiRequests, unexpectedRequests } = await installNetworkGuard(page, {
      best_flight: selectedFlight,
      all_flights: [selectedFlight],
      result_status: 'success',
    }, {
      handoffStatus: 429,
      handoffPayload: {
        detail: {
          error: 'traveler_provider_allowance_exceeded',
          reset_at: '2099-03-04T05:06:07+00:00',
        },
      },
    });

    await page.goto('/planner');
    await requestPlan(page, INITIAL_QUERY);
    const row = page.getByTestId('flight-result').first();
    await row.getByTestId('resolve-provider').click();
    await expect(row.getByRole('status')).toContainText('search allowance is temporarily used up');
    await expect(row.getByRole('status')).toContainText('2099');
    await expect(row.getByTestId('provider-link')).toHaveCount(0);
    expect(apiRequests.filter(({ path }) => path === '/booking/handoff/resolve')).toHaveLength(1);
    expect(unexpectedRequests).toEqual([]);
  });

  test('loads Tailwind runtime utilities for the entry layout', async ({ page }) => {
    await page.goto('/#explore');
    const shell = page.locator('main').first();
    await expect(shell).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Visions of Escape' })).toBeVisible();
    const renderedStyle = await page.getByRole('heading', { name: 'Visions of Escape' }).evaluate((element) => {
      const style = getComputedStyle(element);
      return { color: style.color, fontFamily: style.fontFamily, lineHeight: style.lineHeight };
    });
    expect(renderedStyle.fontFamily.toLowerCase()).toContain('noto serif');
    expect(renderedStyle.color).not.toBe('rgb(0, 0, 0)');
    const planButton = page.getByRole('button', { name: 'Plan Trip' });
    const buttonStyle = await planButton.evaluate((element) => {
      const style = getComputedStyle(element);
      return { background: style.backgroundColor, fontFamily: style.fontFamily, height: element.getBoundingClientRect().height };
    });
    expect(buttonStyle.height).toBeGreaterThan(0);
    expect(buttonStyle.fontFamily.toLowerCase()).toContain('manrope');
    expect(buttonStyle.background).not.toBe('rgba(0, 0, 0, 0)');
  });

  test('keeps the Explore controls usable at 320px and 390px widths', async ({ page }) => {
    for (const width of [320, 390]) {
      await page.setViewportSize({ width, height: 844 });
      await page.goto('/#explore');
      const mobileMenu = page.getByRole('button', { name: 'Open navigation menu' });
      if (await mobileMenu.isVisible()) await mobileMenu.click();
      const plannerLink = page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'Planner' });
      const input = page.getByRole('textbox', { name: 'Describe the trip you want to plan' });
      const planButton = page.getByRole('button', { name: 'Plan Trip' });
      await expect(plannerLink).toBeVisible();
      await expect(input).toBeVisible();
      await expect(planButton).toBeVisible();
      const geometry = await page.evaluate(() => {
        const rect = (selector: string) => document.querySelector(selector)?.getBoundingClientRect();
        const inputRect = rect('input[aria-label="Describe the trip you want to plan"]');
        const buttonRect = rect('button[type="submit"]');
        const plannerRect = [...document.querySelectorAll('a')].find((a) => a.textContent?.trim() === 'Planner')?.getBoundingClientRect();
        const toggleRect = document.querySelector('.pilot-transparency__toggle')?.getBoundingClientRect();
        return { inputRect, buttonRect, plannerRect, toggleRect, scrollWidth: document.documentElement.scrollWidth, clientWidth: document.documentElement.clientWidth };
      });
      expect(geometry.scrollWidth).toBeLessThanOrEqual(geometry.clientWidth);
      expect(geometry.plannerRect?.right).toBeLessThanOrEqual(width);
      expect(geometry.inputRect?.right).toBeLessThanOrEqual(width);
      expect(geometry.buttonRect?.right).toBeLessThanOrEqual(width);
      expect(geometry.buttonRect?.top).toBeGreaterThanOrEqual(geometry.inputRect?.bottom ?? 0);
      await input.focus();
      await expect(input).toBeFocused();
      expect(geometry.toggleRect?.top ?? 0).toBeGreaterThanOrEqual(geometry.inputRect?.bottom ?? 0);
    }
  });
});
