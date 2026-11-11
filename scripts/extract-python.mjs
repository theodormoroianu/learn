// Extracts every runnable Python snippet from the lesson sources:
//   - the `code={`...`}` of each <PyRunner>
//   - the assembled *correct* solution + harness of each Python code question
// Usage: node scripts/extract-python.mjs [out.json]
import fs from 'node:fs';
import path from 'node:path';
import { createServer } from 'vite';

const root = path.resolve(import.meta.dirname, '..');
const out = process.argv[2] ?? path.join(root, 'python-cells.json');
const contentDir = path.join(root, 'src/content');

const server = await createServer({ root, logLevel: 'error', server: { middlewareMode: true }, appType: 'custom' });
const files = [];
const walk = (d) =>
  fs.readdirSync(d, { withFileTypes: true }).forEach((e) =>
    e.isDirectory() ? walk(path.join(d, e.name)) : /^(l\d+|quiz)\.tsx$/.test(e.name) && files.push(path.join(d, e.name))
  );
walk(contentDir);

const dedent = (s) => {
  const lines = s.replace(/^\n+|\s+$/g, '').split('\n');
  const ind = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)[0].length));
  return lines.map((l) => l.slice(ind)).join('\n');
};

const cells = [];
for (const f of files.sort()) {
  const rel = path.relative(contentDir, f);
  const src = fs.readFileSync(f, 'utf8');
  const re = /<PyRunner[\s\S]*?code=\{`([\s\S]*?)`\}/g;
  let m;
  let i = 0;
  // template-literal semantics: \\ -> \ and \` -> `
  while ((m = re.exec(src))) cells.push({ id: `${rel}#cell${i++}`, kind: 'cell', code: dedent(m[1].replace(/\\`/g, '`').replace(/\\\\/g, '\\')) });
  const mod = await server.ssrLoadModule(f);
  const qs = mod.quiz ?? mod.default;
  if (Array.isArray(qs))
    qs.forEach((q, qi) => {
      if (q.type !== 'code' || q.lang !== 'python') return;
      const code = q.lines.map((l) => (typeof l === 'string' ? l : l.options[l.answer])).join('\n');
      cells.push({ id: `${rel}#quiz${qi}`, kind: q.harness ? 'quiz' : 'quiz-no-harness', code: code + '\n\n' + (q.harness ?? '') });
    });
}
fs.writeFileSync(out, JSON.stringify(cells, null, 1));
console.log(`extracted ${cells.length} Python snippets -> ${path.relative(process.cwd(), out)}`);
await server.close();
