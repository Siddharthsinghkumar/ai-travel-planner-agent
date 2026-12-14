import { expect, test, type Route } from '@playwright/test';

const API_ORIGIN = 'http://127.0.0.1:8010';

test('mobile pilot information explains data use and clears the browser invite', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route('**/*', async (route: Route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === 'http://127.0.0.1:5174') return route.continue();
    if (url.origin !== API_ORIGIN) return route.abort();
    if (url.pathname === '/analytics/event') return route.fulfill({ status: 204, body: '' });
    return route.abort();
  });

  await page.addInitScript(() => window.localStorage.setItem('travelyst_auth_token', 'synthetic-invite-token'));
  await page.goto('/');
  await page.getByRole('button', { name: 'Free pilot · privacy & help' }).click();

  await expect(page.getByRole('heading', { name: 'What happens when you try it' })).toBeVisible();
  await expect(page.getByText(/no payment flow, ticket sale, account/i)).toBeVisible();
  await expect(page.getByText(/local or cloud AI/i)).toBeVisible();
  await expect(page.getByText(/limited aggregate event counts/i)).toBeVisible();
  await expect(page.getByText(/reply privately to the person who invited you/i)).toBeVisible();
  await expect(page.getByText('Invite stored in this browser.')).toBeVisible();

  await page.getByRole('button', { name: 'Clear invite' }).click();
  await expect(page.getByText('No invite stored in this browser.')).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem('travelyst_auth_token'))).toBeNull();
});
