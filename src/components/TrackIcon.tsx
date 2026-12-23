import { BrainCircuit, CodeXml, Sigma, Terminal } from 'lucide-react';
import type { TrackId } from '../content/types';

export function TrackIcon({ id }: { id: TrackId }) {
  if (id === 'cpp') return <CodeXml />;
  if (id === 'python') return <Terminal />;
  if (id === 'llm') return <BrainCircuit />;
  return <Sigma />;
}
