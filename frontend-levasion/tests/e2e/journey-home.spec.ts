import { expect, test, type Route } from '@playwright/test';

const query = 'A quiet mountain escape from Delhi with slow mornings.';

async function blockExternalNetwork(route: Route) {
  const url = new URL(route.request().url());
  if (url.origin === 'http://127.0.0.1:5174') {
    await route.continue();
    return;
  }
  await route.abort();
}

test.describe('Digital Concierge journey home', () => {
  test.beforeEach(async ({ page }) => {
    await page.route('**/*', blockExternalNetwork);
  });

  test('renders the new home at desktop and compact mobile widths without overlap', async ({ page }) => {
    for (const width of [320, 390, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto('/');
      await expect(page.getByRole('heading', { name: 'The Art of the Journey' })).toBeVisible();
      const layout = await page.evaluate(() => {
        const main = document.querySelector('main')?.getBoundingClientRect();
        const hero = document.querySelector('.journey-hero')?.getBoundingClientRect();
        const header = document.querySelector('.site-header')?.getBoundingClientRect();
        return {
          scrollWidth: document.documentElement.scrollWidth,
          clientWidth: document.documentElement.clientWidth,
          heroBottom: hero?.bottom ?? 0,
          headerBottom: header?.bottom ?? 0,
          mainRight: main?.right ?? 0,
        };
      });
      expect(layout.scrollWidth).toBeLessThanOrEqual(layout.clientWidth);
      expect(layout.mainRight).toBeLessThanOrEqual(width);
      expect(layout.heroBottom).toBeGreaterThan(layout.headerBottom);
    }
  });

  test('loads the supplied Journey artwork, including mountain imagery', async ({ page }) => {
    await page.goto('/');
    const images = page.locator('img');
    await expect(images).toHaveCount(5);
    for (let index = 0; index < await images.count(); index += 1) {
      const image = images.nth(index);
      await image.scrollIntoViewIfNeeded();
      await expect.poll(() => image.evaluate((element) => element.naturalWidth)).toBeGreaterThan(0);
    }
    const loaded = await images.evaluateAll((els) => els.map((img) => ({ src: img.currentSrc, width: img.naturalWidth, height: img.naturalHeight })));
    expect(loaded.every((image) => image.width > 0 && image.height > 0)).toBeTruthy();
    expect(loaded.some((image) => /alpine-lake-dawn|mountain/i.test(image.src))).toBeTruthy();
  });

  test('home links open Explorer and the footer Journal opener', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('link', { name: 'Explore' }).first().click();
    await expect(page).toHaveURL(/\/#explore$/);
    await expect(page.getByRole('heading', { name: 'Visions of Escape' })).toBeVisible();

    await page.getByRole('link', { name: 'Journal' }).click();
    await expect(page).toHaveURL(/\/#journal$/);
    await expect(page.getByRole('dialog', { name: 'The Vertical Village' })).toBeVisible();
  });

  test('390px Menu discloses navigation, closes on Escape, and navigates for real', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/');
    const menu = page.getByRole('button', { name: 'Open navigation menu' });
    await expect(menu).toBeVisible();
    await menu.click();
    const navigation = page.getByRole('navigation', { name: 'Primary navigation' });
    await expect(navigation).toBeVisible();
    await expect(navigation.getByRole('link', { name: 'Explore' })).toBeVisible();
    await expect(navigation.getByRole('link', { name: 'Planner' })).toBeVisible();
    await expect(navigation.getByRole('link', { name: 'Itineraries' })).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('button', { name: 'Open navigation menu' })).toBeFocused();
    await expect(navigation).toBeHidden();

    await menu.click();
    await navigation.getByRole('link', { name: 'Planner' }).click();
    await expect(page).toHaveURL(/\/planner$/);
  });

  test('typed home query reaches Planner with the query and makes no automatic request', async ({ page }) => {
    const requests: string[] = [];
    page.on('request', (request) => {
      if (/\/ask(?:\?|$)|\/v2\/ask/.test(request.url())) requests.push(request.url());
    });
    await page.goto('/');
    const input = page.getByRole('textbox', { name: 'Describe the trip you want to plan' });
    await input.fill(query);
    await page.getByRole('button', { name: 'Plan Trip' }).click();
    await expect(page).toHaveURL(/\/planner$/);
    await expect(page.getByLabel('Your trip request')).toHaveValue(query);
    expect(requests).toEqual([]);
  });

  test('sample corridor controls stay local and show each visual state', async ({ page }) => {
    await page.goto('/');
    const corridor = page.getByRole('region', { name: 'Your Private Corridor' });
    await corridor.getByRole('button', { name: 'View Details' }).click();
    await expect(corridor.getByText('Sample cabin:')).toBeVisible();
    await corridor.getByRole('button', { name: 'SELECT' }).click();
    await expect(corridor.getByRole('button', { name: 'Selected' })).toBeVisible();
    await corridor.getByRole('button', { name: 'Pass' }).click();
    await expect(corridor).toContainText('Sample itinerary passed. Nothing was saved or sent.');
    await corridor.getByRole('button', { name: 'Choose again' }).click();
    await expect(corridor.getByRole('button', { name: 'SELECT' })).toBeVisible();
    await corridor.getByRole('button', { name: 'Authorize' }).click();
    await expect(corridor).toContainText('Example authorization recorded locally. No booking was made.');
    await corridor.getByRole('button', { name: 'Acknowledge' }).click();
    await expect(corridor.getByRole('button', { name: 'Acknowledge' })).toHaveCount(0);
  });
});
