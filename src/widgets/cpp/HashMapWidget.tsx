import { useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Hash, Plus, RotateCcw, Search } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Slider, Stat } from '../../components/ui/Controls';

const PRIMES = [2, 5, 11, 23, 47, 97, 199];
const WORDS = ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOG', 'META', 'TSLA', 'BRK', 'JPM', 'V', 'XOM', 'UNH', 'JNJ', 'WMT', 'MA', 'PG', 'HD', 'CVX', 'KO', 'PEP', 'COST', 'AVGO', 'ORCL', 'BAC', 'ADBE', 'CRM', 'NFLX', 'AMD', 'INTC', 'CSCO'];

function fnv(s: string) {
  let h = 2166136261;
  for (const c of s) {
    h ^= c.charCodeAt(0);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

/** Separate-chaining hash table like std::unordered_map (libstdc++ uses prime bucket counts). */
export function HashMapWidget() {
  const [keys, setKeys] = useState<string[]>(['AAPL', 'MSFT', 'NVDA']);
  const [hashKind, setHashKind] = useState<'good' | 'bad'>('good');
  const [maxLoad, setMaxLoad] = useState(1);
  const [probe, setProbe] = useState<string | null>(null);
  const [rehashes, setRehashes] = useState(0);

  const hash = (k: string) => (hashKind === 'good' ? fnv(k) : k.length);

  const buckets = useMemo(() => {
    let i = 0;
    while (keys.length / PRIMES[i] > maxLoad && i < PRIMES.length - 1) i++;
    return PRIMES[i];
  }, [keys.length, maxLoad]);

  const table = useMemo(() => {
    const t: string[][] = Array.from({ length: buckets }, () => []);
    // libstdc++ inserts new nodes at the front of their bucket
    for (const k of keys) t[hash(k) % buckets].unshift(k);
    return t;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keys, buckets, hashKind]);

  const insert = () => {
    const pool = WORDS.filter((w) => !keys.includes(w));
    if (!pool.length) return;
    const k = pool[Math.floor(Math.random() * pool.length)];
    const nextLen = keys.length + 1;
    if (nextLen / buckets > maxLoad) setRehashes((r) => r + 1);
    setKeys([...keys, k]);
    setProbe(k);
  };
  const find = () => {
    const k = keys[Math.floor(Math.random() * keys.length)];
    setProbe(k);
  };

  const probeBucket = probe ? hash(probe) % buckets : -1;
  const longest = Math.max(...table.map((b) => b.length));
  const comparisons = probe ? table[probeBucket].indexOf(probe) + 1 : 0;

  return (
    <Widget
      title="unordered_map: buckets, chains & rehashing"
      icon={<Hash />}
      help={
        <>
          <p>
            Each row is a <strong>bucket</strong>. A key goes to bucket <code>hash(key) % bucket_count()</code>. Keys
            that land in the same bucket form a linked chain of nodes (each node is a separate heap allocation holding
            the key/value pair and a <code>next</code> pointer).
          </p>
          <p>
            The <strong>load factor</strong> is <code>size() / bucket_count()</code>. When an insert would push it above{' '}
            <code>max_load_factor()</code> (default 1.0), the table <strong>rehashes</strong>: allocates a larger bucket
            array (libstdc++ picks the next prime from a table) and relinks every node into its new bucket. Nodes are
            not reallocated, so references to elements remain valid, but iterators are invalidated.
          </p>
          <p>
            Switch to the <strong>bad hash</strong> (hash = string length) to see what a poor hash function does: many
            keys pile into a few buckets and lookups degrade towards O(n). This is also the basis of hash-flooding
            denial-of-service attacks.
          </p>
          <p>
            <strong>Find</strong> highlights the bucket that is inspected and counts how many key comparisons are needed.
          </p>
        </>
      }
    >
      <div className="row" style={{ marginBottom: 10 }}>
        <Segmented
          value={hashKind}
          onChange={setHashKind}
          options={[
            { value: 'good', label: 'good hash (FNV-1a)' },
            { value: 'bad', label: 'bad hash (length)' },
          ]}
        />
      </div>
      <div style={{ display: 'grid', gap: 4, maxHeight: 380, overflowY: 'auto', paddingRight: 4 }}>
        {table.map((chain, bi) => (
          <motion.div
            layout
            key={`${buckets}-${bi}`}
            className="row"
            style={{
              gap: 6,
              flexWrap: 'nowrap',
              padding: '3px 6px',
              borderRadius: 10,
              background: bi === probeBucket ? 'var(--accent-soft)' : 'transparent',
              transition: 'background .3s',
            }}
          >
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5, color: 'var(--muted)', width: 34, flex: 'none' }}>[{bi}]</span>
            <span className="mem-cell" style={{ width: 22, height: 22, fontSize: 10, flex: 'none', borderStyle: 'solid' }}>
              {chain.length ? '→' : '∅'}
            </span>
            <div className="row" style={{ gap: 4, flexWrap: 'nowrap', overflowX: 'auto' }}>
              <AnimatePresence>
                {chain.map((k) => (
                  <motion.span
                    key={k}
                    layout
                    initial={{ opacity: 0, scale: 0.5 }}
                    animate={{ opacity: 1, scale: 1 }}
                    className="mem-cell used"
                    style={{
                      width: 'auto',
                      padding: '0 8px',
                      height: 24,
                      fontSize: 11,
                      flex: 'none',
                      outline: k === probe ? '2px solid var(--c3)' : undefined,
                      outlineOffset: 1,
                    }}
                  >
                    {k}
                  </motion.span>
                ))}
              </AnimatePresence>
            </div>
          </motion.div>
        ))}
      </div>
      <div className="widget-row">
        <button className="btn btn-sm btn-primary" onClick={insert} disabled={keys.length >= WORDS.length}>
          <Plus /> insert random ticker
        </button>
        <button className="btn btn-sm btn-outline" onClick={find} disabled={!keys.length}>
          <Search /> find a key
        </button>
        <button className="btn btn-sm btn-ghost" onClick={() => (setKeys(['AAPL', 'MSFT', 'NVDA']), setRehashes(0), setProbe(null))}>
          <RotateCcw /> Reset
        </button>
      </div>
      <div className="widget-controls">
        <Slider label="max_load_factor" value={maxLoad} min={0.5} max={3} step={0.25} onChange={setMaxLoad} format={(v) => v.toFixed(2)} />
      </div>
      <div className="stats-row">
        <Stat k="size" v={keys.length} />
        <Stat k="bucket_count" v={buckets} />
        <Stat k="load factor" v={(keys.length / buckets).toFixed(2)} />
        <Stat k="longest chain" v={longest} />
        <Stat k="rehashes" v={rehashes} />
        <Stat k="comparisons" v={probe ? comparisons : '—'} />
      </div>
    </Widget>
  );
}
