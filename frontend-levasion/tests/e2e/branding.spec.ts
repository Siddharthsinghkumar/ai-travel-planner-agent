import { expect, test } from '@playwright/test';

test('serves the L’ÉVASION browser and touch branding', async ({ page, request }) => {
  await page.goto('/');
  const icon = page.locator('link[rel="icon"][type="image/svg+xml"]');
  await expect(icon).toHaveAttribute('href', /\/favicon\.svg\?v=lvasion-/);
  await expect(page.locator('link[rel="apple-touch-icon"]')).toHaveAttribute('href', /\/assets\/lvasion-touch\.png\?v=lvasion-/);

  const svg = await request.get('/favicon.svg?v=lvasion-20261216-1085');
  expect(svg.ok()).toBeTruthy();
  expect(svg.headers()['content-type']).toContain('image/svg+xml');
  expect(await svg.text()).toContain('L’ÉVASION');
  expect(await svg.text()).not.toContain('#863bff');

  const png = await request.get('/assets/lvasion-touch.png?v=lvasion-20261216');
  expect(png.ok()).toBeTruthy();
  expect(png.headers()['content-type']).toContain('image/png');
  const bytes = await png.body();
  expect(bytes.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
  expect(bytes.readUInt32BE(16)).toBe(180);
  expect(bytes.readUInt32BE(20)).toBe(180);
});

test('keeps distinct titles across the five browser routes', async ({ page }) => {
  const routes = [
    ['/', 'L’ÉVASION | Digital Concierge'],
    ['/#explore', 'L’ÉVASION | Visions of Escape'],
    ['/planner', 'L’ÉVASION | Planner'],
    ['/profile', 'L’ÉVASION | Member Atelier'],
    ['/checkout', 'L’ÉVASION | Checkout Preview'],
  ] as const;

  await page.goto(routes[0][0]);
  await expect(page).toHaveTitle(routes[0][1]);
  for (const [route, title] of routes.slice(1)) {
    await page.goto(route);
    await expect(page).toHaveTitle(title);
    await page.goBack();
    await expect(page).toHaveTitle(routes[0][1]);
  }
});

test('keeps footer content contained and legible across narrow and tablet widths', async ({ page }) => {
  await page.goto('/');
  const widths = [320, 390, 768, 812, 1024, 1440];

  for (const width of widths) {
    await page.setViewportSize({ width, height: 700 });
    const footer = page.locator('.site-footer');
    await footer.scrollIntoViewIfNeeded();
    const result = await footer.evaluate((node) => {
      const footerBox = node.getBoundingClientRect();
      const content = [...node.querySelectorAll('a, button, .site-footer__note, .site-footer__intro p')];
      const boxes = content.map((element) => {
        const box = element.getBoundingClientRect();
        return { element, x: box.x, y: box.y, right: box.right, bottom: box.bottom, height: box.height };
      });
      const lineHeight = Number.parseFloat(getComputedStyle(node.querySelector('.site-footer__note')!).lineHeight);
      const note = boxes.find(({ element }) => element.classList.contains('site-footer__note'))!;
      const overlaps = boxes.some((a, index) => boxes.slice(index + 1).some((b) =>
        a.element.parentElement === b.element.parentElement &&
        a.x < b.right && a.right > b.x && a.y < b.bottom && a.bottom > b.y
      ));
      return {
        documentWidth: document.documentElement.scrollWidth,
        viewportWidth: window.innerWidth,
        contained: boxes.every(({ x, right, y, bottom }) => x >= footerBox.x - 1 && right <= footerBox.right + 1 && y >= footerBox.y - 1 && bottom <= footerBox.bottom + 1),
        noteLines: Math.round(note.height / lineHeight),
        overlaps,
      };
    });

    expect(result.documentWidth).toBeLessThanOrEqual(result.viewportWidth);
    expect(result.contained).toBeTruthy();
    expect(result.overlaps).toBeFalsy();
    expect(result.noteLines).toBeLessThanOrEqual(width >= 768 ? 2 : 3);
  }
});
