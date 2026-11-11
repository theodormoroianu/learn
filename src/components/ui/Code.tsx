import { useState } from 'react';
import { Highlight, type PrismTheme } from 'prism-react-renderer';
import { Check, Copy } from 'lucide-react';
import type { Lang } from '../../content/types';

/** Token colours come from CSS variables, so the theme object stays empty. */
const cssTheme: PrismTheme = { plain: {}, styles: [] };

export function Tokens({ code, lang }: { code: string; lang: Lang }) {
  if (lang === 'text') return <>{code}</>;
  return (
    <Highlight code={code} language={lang} theme={cssTheme}>
      {({ tokens, getTokenProps }) => (
        <>
          {tokens.map((line, i) => (
            <span key={i}>
              {line.map((token, k) => {
                if (token.empty) return null; // empty lines carry a '\n' token; we add our own newline below
                const { style: _s, ...p } = getTokenProps({ token });
                return <span key={k} {...p} />;
              })}
              {i < tokens.length - 1 ? '\n' : null}
            </span>
          ))}
        </>
      )}
    </Highlight>
  );
}

interface CodeProps {
  children: string;
  lang?: Lang;
  title?: string;
  /** 1-based line numbers to highlight. */
  hl?: number[];
}

export function Code({ children, lang = 'cpp', title, hl = [] }: CodeProps) {
  const code = dedent(children);
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    });
  };
  return (
    <div className="code-block">
      <div className="code-head">
        <span className="dots">
          <i />
          <i />
          <i />
        </span>
        <span>{title ?? (lang === 'cpp' ? 'C++' : lang === 'python' ? 'Python' : '')}</span>
        <span className="spacer" />
        <button className="copy-btn" onClick={copy} aria-label="Copy code">
          {copied ? <Check /> : <Copy />}
          <span className="hide-sm">{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <Highlight code={code} language={lang === 'text' ? 'markup' : lang} theme={cssTheme}>
        {({ tokens, getLineProps, getTokenProps }) => (
          <pre>
            {tokens.map((line, i) => {
              const { style: _ls, className, ...lp } = getLineProps({ line });
              return (
                <span key={i} {...lp} className={`${className} code-line${hl.includes(i + 1) ? ' hl' : ''}`}>
                  {line.map((token, k) => {
                    const { style: _s, ...tp } = getTokenProps({ token });
                    return <span key={k} {...tp} />;
                  })}
                </span>
              );
            })}
          </pre>
        )}
      </Highlight>
    </div>
  );
}

/** Strip common leading indentation and surrounding blank lines from template literals. */
export function dedent(s: string) {
  const lines = s.replace(/^\n+|\s+$/g, '').split('\n');
  const indent = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length));
  return lines.map((l) => l.slice(indent)).join('\n');
}
