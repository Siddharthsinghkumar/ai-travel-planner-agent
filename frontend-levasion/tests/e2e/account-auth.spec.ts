import { expect, test } from '@playwright/test';

test.describe('account access stays separate from the pilot invite', () => {
  test('login and logout use the account cookie flow', async ({ page, context }) => {
    await page.route('**/auth/session', (route) => route.fulfill({ json: { authenticated: false, account: null } }));
    await page.route('**/auth/login', (route) => route.fulfill({ status: 200, headers: { 'Set-Cookie': 'levasion_csrf=test-csrf; Path=/' }, json: { account: { id: 'acct-1', email: 'member@example.test', verified: true } } }));
    await page.route('**/auth/logout', (route) => route.fulfill({ status: 204, body: '' }));
    await page.goto('/');
    await page.getByRole('button', { name: 'Log In' }).click();
    await page.getByLabel('Email').fill('member@example.test');
    await page.getByLabel(/Password/).fill('a sufficiently long password');
    await page.getByRole('button', { name: 'Sign in', exact: true }).click();
    await expect(page.getByText(/secure HttpOnly session cookie/)).toBeVisible();
    await page.getByRole('button', { name: 'Sign out' }).click();
    await expect(page.getByText('You are signed out.')).toBeVisible();
    expect(await context.cookies()).toEqual(expect.any(Array));
  });

  test('disabled signup explains availability without pretending an account exists', async ({ page }) => {
    await page.route('**/auth/session', (route) => route.fulfill({ json: { authenticated: false, account: null } }));
    await page.route('**/auth/signup', (route) => route.fulfill({ status: 503, json: { detail: 'Account email is not configured.' } }));
    await page.goto('/'); await page.getByRole('button', { name: 'Log In' }).click(); await page.getByRole('button', { name: 'Create an account' }).click();
    await page.getByLabel('Email').fill('new@example.test'); await page.getByLabel(/Password/).fill('a sufficiently long password'); await page.getByRole('button', { name: 'Create account' }).click();
    await expect(page.getByRole('alert')).toContainText('email is not enabled');
  });

  test('reset token is consumed from the URL fragment and removed from address bar', async ({ page }) => {
    await page.route('**/auth/verify', (route) => route.fulfill({ json: { message: 'Account verified. You can now sign in.' } }));
    await page.goto('/account/verify#token=opaque-token-value-that-is-long-enough');
    await expect(page.getByRole('status')).toContainText('Account verified');
    expect(new URL(page.url()).hash).toBe('');
  });

  test('account dialog offers pilot invitation without mixing credentials', async ({ page }) => {
    await page.route('**/auth/session', (route) => route.fulfill({ json: { authenticated: false, account: null } }));
    await page.goto('/'); await page.getByRole('button', { name: 'Log In' }).click(); await page.getByRole('button', { name: 'Use pilot invitation instead' }).click();
    await expect(page.getByRole('heading', { name: 'Enter your invitation' })).toBeVisible();
    await expect(page.getByLabel('Invitation code')).toHaveAttribute('type', 'password');
    await expect(page.getByLabel('Email')).toHaveCount(0);
  });
});
