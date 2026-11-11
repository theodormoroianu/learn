import type { ReactNode } from 'react';
import { M } from './Math';

/**
 * Render a string with lightweight inline markup:
 *   `code`   → <code>
 *   $tex$    → KaTeX
 *   **bold** → <strong>
 * Non-string nodes are passed through untouched.
 */
export function Rich({ children }: { children: ReactNode }) {
  if (typeof children !== 'string') return <>{children}</>;
  const parts: ReactNode[] = [];
  const re = /(`[^`]+`|\$[^$]+\$|\*\*[^*]+\*\*)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let k = 0;
  while ((m = re.exec(children))) {
    if (m.index > last) parts.push(children.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith('`')) parts.push(<code key={k++}>{tok.slice(1, -1)}</code>);
    else if (tok.startsWith('$')) parts.push(<M key={k++}>{tok.slice(1, -1)}</M>);
    else parts.push(<strong key={k++}>{tok.slice(2, -2)}</strong>);
    last = m.index + tok.length;
  }
  if (last < children.length) parts.push(children.slice(last));
  return <span className="rich">{parts}</span>;
}
