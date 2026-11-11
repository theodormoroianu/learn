import fs from 'node:fs';
import { expect, test } from '@playwright/test';

/**
 * Runs every Python snippet (lesson cells + assembled quiz solutions) inside the real
 * in-browser CPython (Pyodide) worker. Needs network access to the Pyodide CDN.
 * Generate the input first: node scripts/extract-python.mjs python-cells.json
 */
const file = process.env.PY_CELLS ?? 'python-cells.json';
const cells: { id: string; kind: string; code: string }[] = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : [];

test.describe('@pyodide in-browser Python', () => {
  test.skip(!cells.length, `no ${file}; run scripts/extract-python.mjs first`);
  test.describe.configure({ mode: 'serial' });

  test('every snippet runs without errors', async ({ page }, info) => {
    test.skip(info.project.name !== 'desktop', 'run once');
    test.setTimeout(30 * 60_000);
    await page.goto('/#/python/foundations/python');
    const runner = page.locator('.runner').first();
    const runBtn = runner.locator('button[title^="Run"]');
    const failures: string[] = [];
    for (const c of cells) {
      await runner.locator('textarea').fill(c.code);
      await runBtn.click();
      await expect(runBtn).toBeDisabled({ timeout: 5_000 }).catch(() => {});
      await expect(runBtn).toBeEnabled({ timeout: 240_000 });
      const out = (await runner.locator('.runner-out').innerText().catch(() => '')) ?? '';
      const bad =
        /Traceback \(most recent call last\)|panicked|Could not start|Interpreter restarted/.test(out) ||
        (c.kind === 'quiz' && !out.includes('all tests passed'));
      if (bad) failures.push(`${c.id}\n${out.slice(-1200)}`);
    }
    expect(failures, failures.join('\n\n----\n\n')).toEqual([]);
  });
});
