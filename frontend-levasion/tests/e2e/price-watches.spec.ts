import { expect, test } from '@playwright/test';

test('member price watches show owned watches, alerts, stop, acknowledge, and eligible booking setup', async ({ page }) => {
  await page.addInitScript(() => window.localStorage.setItem('travelyst_auth_token', 'test-member-token'));
  await page.route('**/me/preferences', (route) => route.fulfill({ json: { principal_id: 'member', display_name: 'Sid', travel_style: null, updated_at: null } }));
  await page.route('**/me/itineraries', (route) => route.fulfill({ json: [] }));
  await page.route('**/price-tracking/status', (route) => route.fulfill({ json: { enabled: true, watch_contract: { durable_persistence: true, owner_scoped: true } } }));
  await page.route('**/price-tracking/watches', (route) => route.fulfill({ json: { count: 1, items: [{ id: 4, booking_id: 11, origin: 'DEL', destination: 'CDG', travel_date: '2027-04-12', baseline_price: 28400, currency: 'INR', threshold_pct: 5, status: 'ACTIVE' }] } }));
  await page.route('**/price-tracking/alerts', (route) => route.fulfill({ json: { count: 1, items: [{ alert_id: 9, booking_id: 11, origin: 'DEL', destination: 'CDG', travel_date: '2027-04-12', held_price_inr: 28400, new_price_inr: 25100, drop_pct: 11.6, created_at: '2026-12-26T00:00:00Z' }] } }));
  await page.route('**/bookings?status=HELD&limit=100', (route) => route.fulfill({ json: { count: 1, items: [{ id: 12, status: 'HELD', flight: { origin: 'BOM', destination: 'FCO', date: '2027-05-01', price_inr: 31900, airline: 'AZ', flight_no: 'AZ123' } }] } }));
  await page.route('**/price-tracking/alerts/9/ack', (route) => route.fulfill({ json: { alert_id: 9, acknowledged: true } }));
  await page.route('**/price-tracking/watches/4/stop', (route) => route.fulfill({ json: { watch_id: 4, status: 'STOPPED' } }));
  await page.route('**/booking/track-price', (route) => route.fulfill({ json: { success: true, tracking_state: { watch_id: 15, watch_persistence: 'durable' } } }));

  await page.goto('/profile');
  await expect(page.getByRole('heading', { name: 'Price alerts' })).toBeVisible();
  await expect(page.getByRole('article').filter({ hasText: 'Active watch' }).getByRole('heading', { name: 'DEL → CDG' })).toBeVisible();
  await page.getByRole('button', { name: 'Acknowledge' }).click();
  await expect(page.getByRole('button', { name: 'Acknowledge' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Stop watch' }).click();
  await expect(page.getByText('Price watch stopped.')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Track this fare' })).toBeVisible();
  await page.getByRole('button', { name: 'Track this fare' }).click();
  await expect(page.getByText('Price tracking is active for this owned booking.')).toBeVisible();
});

test('member price watches explain when tracking is disabled', async ({ page }) => {
  await page.addInitScript(() => window.localStorage.setItem('travelyst_auth_token', 'test-member-token'));
  await page.route('**/me/preferences', (route) => route.fulfill({ json: { principal_id: 'member', display_name: 'Sid', travel_style: null, updated_at: null } }));
  await page.route('**/me/itineraries', (route) => route.fulfill({ json: [] }));
  await page.route('**/price-tracking/status', (route) => route.fulfill({ json: { enabled: false } }));
  await page.goto('/profile');
  await expect(page.getByRole('heading', { name: 'Tracking is paused' })).toBeVisible();
  await expect(page.getByText(/no watch will be created/i)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Track this fare' })).toHaveCount(0);
});
