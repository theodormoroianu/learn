import type { ReactNode } from 'react';
import { Info, Lightbulb, TriangleAlert } from 'lucide-react';

const icons = { info: Info, tip: Lightbulb, warn: TriangleAlert };

export function Callout({ kind = 'info', title, children }: { kind?: keyof typeof icons; title?: ReactNode; children: ReactNode }) {
  const Icon = icons[kind];
  return (
    <div className={`callout ${kind}`}>
      <Icon />
      <div>
        {title && <span className="callout-title">{title}</span>}
        {children}
      </div>
    </div>
  );
}
