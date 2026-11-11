import { expect, test, type Page } from '@playwright/test';
import { routes } from './routes';

function trackErrors(page: Page) {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(`console: ${m.text()}`);
  });
  return errors;
}

/** Elements sticking out past the right edge of the viewport (body has overflow-x hidden, so check bounds). */
async function overflowing(page: Page) {
  const width = page.viewportSize()!.width;
  return page.evaluate((vw) => {
    const out: string[] = [];
    for (const el of document.querySelectorAll<HTMLElement>('body *')) {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.right <= vw + 1) continue;
      let a = el.parentElement;
      let clipped = false;
      while (a && a !== document.body) {
        if (getComputedStyle(a).overflowX !== 'visible' && a.getBoundingClientRect().right <= vw + 1) {
          clipped = true;
          break;
        }
        a = a.parentElement;
      }
      if (!clipped) out.push(`${el.tagName.toLowerCase()}.${el.className} "${(el.textContent ?? '').trim().slice(0, 40)}"`);
    }
    return out.slice(0, 5);
  }, width);
}

for (const route of routes) {
  test(`renders ${route}`, async ({ page }) => {
    const errors = trackErrors(page);
    await page.goto(`/#${route}`);
    await expect(page.locator('.app-header')).toBeVisible();
    if (route.split('/').length === 4 && !route.endsWith('/quiz')) {
      await expect(page.locator('.prose').first()).toBeVisible();
      await expect(page.locator('.quiz')).toBeVisible();
    }
    if (route.endsWith('/quiz')) await expect(page.locator('.quiz')).toBeVisible();
    // scroll through so in-view animations and lazy widgets mount
    const h = await page.evaluate(() => document.body.scrollHeight);
    for (let y = 0; y < h; y += 700) await page.evaluate((y) => window.scrollTo(0, y), y);
    await page.waitForTimeout(300);
    expect(await page.locator('.katex-error').count(), 'KaTeX parse errors').toBe(0);
    expect(await overflowing(page), 'elements overflow the viewport horizontally').toEqual([]);
    expect(errors).toEqual([]);
  });
}

test('quiz: answering a question shows feedback and progress persists', async ({ page }) => {
  await page.goto('/#/cpp/modern/raii');
  const quiz = page.locator('.quiz');
  await quiz.scrollIntoViewIfNeeded();
  await quiz.locator('.q-option').first().click();
  await quiz.getByRole('button', { name: 'Check answer' }).click();
  await expect(quiz.locator('.q-feedback')).toBeVisible();
  await page.reload();
  await expect(page.locator('.side-dot.visited, .side-dot.done').first()).toBeAttached();
});

test('code question: slots can be filled and checked', async ({ page }) => {
  await page.goto('/#/cpp/modern/quiz');
  const quiz = page.locator('.quiz');
  // jump to the last question (a code question)
  await quiz.locator('.quiz-steps button').last().click();
  const slots = quiz.locator('.cq-slot');
  await expect(slots.first()).toBeVisible();
  const n = await slots.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const slot = slots.nth(i);
    if ((await slot.locator('.cq-choices').count()) === 0) await slot.locator('.cq-slot-btn').click();
    await slot.locator('.cq-choice').first().click();
  }
  await quiz.getByRole('button', { name: 'Check answer' }).click();
  await expect(quiz.locator('.q-feedback')).toBeVisible();
});

test('help popover opens and closes', async ({ page }) => {
  await page.goto('/#/cpp/modern/raii');
  await page.locator('.help-btn').first().click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
});

test('theme toggle switches data-theme', async ({ page }) => {
  await page.goto('/#/');
  const before = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.getByRole('button', { name: 'Toggle theme' }).click();
  await expect.poll(() => page.evaluate(() => document.documentElement.dataset.theme)).not.toBe(before);
});
