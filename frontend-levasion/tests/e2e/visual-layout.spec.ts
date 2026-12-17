import { expect, test } from '@playwright/test';

test.describe('planner responsive geometry', () => {
  test('keeps the fixed-nav header visible and workspace panels usable', async ({ page }) => {
    for (const width of [320, 390, 768, 812, 1024, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto('/planner');

      const navBox = await page.locator('.site-header').boundingBox();
      const eyebrowBox = await page.locator('.planner-atelier__eyebrow').boundingBox();
      const mainBox = await page.locator('.planner-atelier__main').boundingBox();
      const canvasBox = await page.locator('.planner-atelier__canvas').boundingBox();
      const segmentsBox = await page.locator('.planner-atelier__segments').boundingBox();
      const insightsBox = await page.locator('.planner-atelier__insights').boundingBox();

      expect(navBox).not.toBeNull();
      expect(eyebrowBox).not.toBeNull();
      expect(mainBox).not.toBeNull();
      expect(canvasBox).not.toBeNull();
      expect(segmentsBox).not.toBeNull();
      expect(insightsBox).not.toBeNull();

      // The session eyebrow is the first visible planner content and must clear
      // the fixed site header at every supported breakpoint.
      expect(eyebrowBox!.y).toBeGreaterThanOrEqual(navBox!.y + navBox!.height - 1);

      // All workspace columns must retain a meaningful width and the document
      // must not grow horizontally from a collapsed or overflowing panel.
      expect(canvasBox!.width).toBeGreaterThan(0);
      expect(segmentsBox!.width).toBeGreaterThanOrEqual(180);
      expect(insightsBox!.width).toBeGreaterThanOrEqual(180);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

      if (width <= 390) {
        expect(Math.abs(segmentsBox!.width - mainBox!.width)).toBeLessThanOrEqual(1);
        expect(Math.abs(insightsBox!.width - mainBox!.width)).toBeLessThanOrEqual(1);
        expect(Math.abs(canvasBox!.width - mainBox!.width)).toBeLessThanOrEqual(1);
      }
    }
  });
});
