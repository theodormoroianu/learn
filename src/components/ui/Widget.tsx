import type { ReactNode } from 'react';
import { motion } from 'motion/react';
import { Sparkles } from 'lucide-react';
import { Help } from './Help';

interface WidgetProps {
  title: string;
  children: ReactNode;
  icon?: ReactNode;
  /** Detailed explanation shown in the (?) popover of the widget header. */
  help?: ReactNode;
  helpTitle?: string;
}

export function Widget({ title, children, icon, help, helpTitle }: WidgetProps) {
  return (
    <motion.section
      className="widget"
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-60px' }}
      transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="widget-head">
        <span className="wico">{icon ?? <Sparkles />}</span>
        <h4>{title}</h4>
        {help && <Help title={helpTitle ?? `How this widget works`}>{help}</Help>}
      </div>
      <div className="widget-body">{children}</div>
    </motion.section>
  );
}
