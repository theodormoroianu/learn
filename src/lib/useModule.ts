import { useEffect, useState } from 'react';

const cache = new Map<() => Promise<unknown>, unknown>();

/** Load a lazily imported module, caching by loader function. */
export function useModule<T>(loader: (() => Promise<T>) | undefined): T | null {
  const [mod, setMod] = useState<T | null>(() => (loader && (cache.get(loader) as T)) || null);
  useEffect(() => {
    if (!loader) return;
    const hit = cache.get(loader) as T | undefined;
    if (hit) {
      setMod(hit);
      return;
    }
    setMod(null);
    let live = true;
    loader().then((m) => {
      cache.set(loader, m);
      if (live) setMod(m);
    });
    return () => {
      live = false;
    };
  }, [loader]);
  return mod;
}
