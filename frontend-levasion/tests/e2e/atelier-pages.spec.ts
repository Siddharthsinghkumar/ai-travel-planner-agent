import { expect, test } from '@playwright/test';

test.describe('atelier page interactions', () => {
  test('Explorer filters and click-to-plan stay local until the user submits', async ({ page }) => {
    const planningRequests: string[] = [];
    page.on('request', (request) => {
      if (request.url().includes('/ask')) planningRequests.push(request.url());
    });

    await page.goto('/#explore');
    await page.getByRole('button', { name: /^Climate/ }).click();
    await page.getByRole('button', { name: 'Warm', exact: true }).click();
    await expect(page.getByRole('button', { name: /^Warm/ })).toHaveAttribute('aria-expanded', 'false');
    await expect(page.getByRole('button', { name: /^Warm/ })).toHaveClass(/is-selected/);

    await page.getByRole('button', { name: /Amalfi Coast/ }).click();
    const query = page.getByRole('textbox', { name: 'Describe the trip you want to plan' });
    await expect(query).toHaveValue(/Amalfi Coast/);
    expect(planningRequests).toEqual([]);
    await page.getByRole('button', { name: 'Plan Trip' }).click();
    await expect(page).toHaveURL(/\/planner$/);
    await expect(page.getByLabel('Your trip request')).toHaveValue(/Amalfi Coast/);
    expect(planningRequests).toEqual([]);
  });

  test('member profile loads, saves preferences, manages journeys, and clears on logout', async ({ page }) => {
    let preferences = { principal_id: 'invited_traveler', display_name: 'Sid', travel_style: 'Minimalist Brutalism', updated_at: '2026-12-26T00:00:00Z' };
    let itineraries = [{ id: 7, principal_id: 'invited_traveler', title: 'CDG to MXP · design week', origin: 'CDG', destination: 'MXP', start_date: '2027-04-12', end_date: null, notes: 'CDG to MXP for design week', segments: [{ flight_no: 'AF1234', airline: 'Air France' }], created_at: '2026-12-26T00:00:00Z', updated_at: '2026-12-26T00:00:00Z' }];
    await page.addInitScript(() => window.localStorage.setItem('travelyst_auth_token', 'test-member-token'));
    await page.route('**/me/preferences', async (route) => {
      if (route.request().method() === 'PUT') preferences = { ...preferences, ...route.request().postDataJSON(), updated_at: '2026-12-26T00:01:00Z' };
      await route.fulfill({ json: preferences });
    });
    await page.route('**/me/itineraries**', async (route) => {
      if (route.request().method() === 'DELETE') { itineraries = []; await route.fulfill({ status: 204, body: '' }); return; }
      await route.fulfill({ json: itineraries });
    });
    await page.goto('/profile');
    await expect(page.getByRole('heading', { name: 'Welcome, Sid' })).toBeVisible();
    await expect(page.getByText('CDG → MXP · 2027-04-12')).toBeVisible();
    await page.getByRole('button', { name: /Refine/ }).click();
    await page.getByRole('button', { name: 'Alpine Sanctuary', exact: true }).click();
    await expect(page.getByText('Current preference: Alpine Sanctuary')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Alpine Sanctuary', exact: true })).toHaveClass(/is-selected/);
    await page.getByRole('button', { name: 'Save preferences' }).click();
    await expect(page.getByRole('status')).toContainText('preferences are saved');
    await page.reload();
    await expect(page.getByText('Current preference: Alpine Sanctuary')).toBeVisible();
    await page.getByRole('button', { name: 'Reopen' }).click();
    await expect(page).toHaveURL(/\/planner$/);
    await expect(page.getByLabel('Your trip request')).toHaveValue('CDG to MXP for design week');
    await page.goBack();
    await page.getByRole('button', { name: /Delete CDG to MXP/ }).click();
    await expect(page.getByText('No saved journeys yet')).toBeVisible();
    await page.getByRole('button', { name: 'Clear member session' }).click();
    await expect(page.getByRole('heading', { name: 'Member access' })).toBeVisible();
    await expect(page.getByText('CDG → MXP · 2027-04-12')).toHaveCount(0);
  });

  test('Checkout is an inert preview with identity and payment controls disabled', async ({ page }) => {
    await page.goto('/checkout');
    await expect(page.getByRole('heading', { name: 'Authorization preview only' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Select File' })).toBeDisabled();
    await expect(page.getByLabel('Legal First Name')).toBeDisabled();
    await expect(page.getByLabel('Legal Last Name')).toBeDisabled();
    await expect(page.getByRole('button', { name: /authorization unavailable/i })).toBeDisabled();
    await expect(page.getByText('No payment collected')).toBeVisible();
  });

  test('Journal opens, closes, and reopens from Explore and Profile footer', async ({ page }) => {
    await page.goto('/#explore');
    await page.getByRole('link', { name: 'Journal' }).click();
    await expect(page.getByRole('dialog', { name: 'The Vertical Village' })).toBeVisible();
    await page.getByRole('button', { name: 'Close journal' }).click();
    await expect(page.getByRole('dialog', { name: 'The Vertical Village' })).toHaveCount(0);

    await page.getByRole('link', { name: 'Journal' }).click();
    await expect(page.getByRole('dialog', { name: 'The Vertical Village' })).toBeVisible();
    await page.getByRole('button', { name: 'Close journal' }).click();

    await page.goto('/profile');
    await page.getByRole('link', { name: 'Journal' }).click();
    await expect(page).toHaveURL(/\/#journal$/);
    await expect(page.getByRole('dialog', { name: 'The Vertical Village' })).toBeVisible();
  });
});
