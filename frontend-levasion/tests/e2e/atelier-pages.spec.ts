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

  test('Profile refinement changes the sample preference without account behavior', async ({ page }) => {
    await page.goto('/profile');
    await page.getByRole('button', { name: /Refine/ }).click();
    await page.getByRole('button', { name: 'Alpine Sanctuary', exact: true }).click();
    await expect(page.getByText('Current preference: Alpine Sanctuary')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Alpine Sanctuary', exact: true })).toHaveClass(/is-selected/);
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
