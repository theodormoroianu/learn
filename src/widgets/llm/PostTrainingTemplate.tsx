import { useMemo, useState } from 'react';
import { MessagesSquare } from 'lucide-react';
import { Widget } from '../../components/ui/Widget';
import { Segmented, Stat } from '../../components/ui/Controls';

type Role = 'system' | 'user' | 'assistant';
interface Msg {
  role: Role;
  content: string;
}

const CONVO: Msg[] = [
  { role: 'system', content: 'You are a concise maths tutor.' },
  { role: 'user', content: 'What is 2 + 3?' },
  { role: 'assistant', content: '2 + 3 = 5.' },
  { role: 'user', content: 'And times 4?' },
  { role: 'assistant', content: '(2 + 3) × 4 = 20.' },
];

export type TemplateId = 'chatml' | 'llama3' | 'gemma';
export type MaskMode = 'assistant' | 'last' | 'all';

/** One rendered piece of the template. `msg` is the index of the message it belongs to (-1 = document prefix). */
export interface Piece {
  text: string;
  special: boolean;
  /** 'content' = the message text, 'header' = role markers, 'end' = end-of-turn token, 'bos' = document start. */
  part: 'content' | 'header' | 'end' | 'bos';
  msg: number;
  role?: Role;
}

/** Render the conversation with a given template, as a list of pieces. */
export function renderTemplate(msgs: Msg[], t: TemplateId): Piece[] {
  const out: Piece[] = [];
  const sp = (text: string, part: Piece['part'], msg: number, role?: Role) => out.push({ text, special: true, part, msg, role });
  const tx = (text: string, part: Piece['part'], msg: number, role?: Role) => out.push({ text, special: false, part, msg, role });
  if (t === 'llama3') sp('<|begin_of_text|>', 'bos', -1);
  if (t === 'gemma') sp('<bos>', 'bos', -1);
  // Gemma has no system role: the system text is prepended to the first user turn.
  const list = t === 'gemma' ? mergeSystem(msgs) : msgs.map((m, i) => ({ ...m, idx: i }));
  for (const m of list) {
    const i = m.idx;
    if (t === 'chatml') {
      sp('<|im_start|>', 'header', i, m.role);
      tx(`${m.role}\n`, 'header', i, m.role);
      tx(m.content, 'content', i, m.role);
      sp('<|im_end|>', 'end', i, m.role);
      tx('\n', 'header', i, m.role);
    } else if (t === 'llama3') {
      sp('<|start_header_id|>', 'header', i, m.role);
      tx(m.role, 'header', i, m.role);
      sp('<|end_header_id|>', 'header', i, m.role);
      tx('\n\n', 'header', i, m.role);
      tx(m.content, 'content', i, m.role);
      sp('<|eot_id|>', 'end', i, m.role);
    } else {
      sp('<start_of_turn>', 'header', i, m.role);
      tx(`${m.role === 'assistant' ? 'model' : 'user'}\n`, 'header', i, m.role);
      tx(m.content, 'content', i, m.role);
      sp('<end_of_turn>', 'end', i, m.role);
      tx('\n', 'header', i, m.role);
    }
  }
  return out;
}

function mergeSystem(msgs: Msg[]) {
  const sys = msgs.find((m) => m.role === 'system');
  const rest = msgs.map((m, i) => ({ ...m, idx: i })).filter((m) => m.role !== 'system');
  if (sys && rest.length && rest[0].role === 'user') rest[0] = { ...rest[0], content: `${sys.content}\n\n${rest[0].content}` };
  return rest;
}

/** Is this piece part of the loss? Assistant content and the end-of-turn token that closes it are trained. */
export function isTrained(p: Piece, mode: MaskMode, lastAssistant: number) {
  if (mode === 'all') return true;
  if (p.role !== 'assistant' || (p.part !== 'content' && p.part !== 'end')) return false;
  return mode === 'assistant' || p.msg === lastAssistant;
}

/** Rough token count: special tokens are 1 token; text is split into words, numbers and punctuation. */
export function roughTokens(p: Piece) {
  if (p.special) return 1;
  return (p.text.match(/\s*[A-Za-z]+|\s*\d|\s*[^\sA-Za-z\d]|\n/g) ?? []).length;
}

const ROLE_COLOR: Record<Role, string> = { system: 'var(--c3)', user: 'var(--c1)', assistant: 'var(--c2)' };

export function PostTrainingTemplateWidget() {
  const [tpl, setTpl] = useState<TemplateId>('chatml');
  const [mode, setMode] = useState<MaskMode>('assistant');
  const pieces = useMemo(() => renderTemplate(CONVO, tpl), [tpl]);
  const lastAssistant = CONVO.map((m) => m.role).lastIndexOf('assistant');
  const total = pieces.reduce((a, p) => a + roughTokens(p), 0);
  const trained = pieces.reduce((a, p) => a + (isTrained(p, mode, lastAssistant) ? roughTokens(p) : 0), 0);

  return (
    <Widget
      title="Chat templates & the SFT loss mask"
      icon={<MessagesSquare />}
      help={
        <>
          <p>
            The same five-message conversation rendered with three real template families: <b>ChatML</b> (Qwen and many
            others), <b>Llama 3</b> and <b>Gemma</b>. Grey chips are special tokens — each is a single token id that a
            user cannot produce by typing the same characters.
          </p>
          <p>
            Highlighted text is what the loss is computed on. With <b>assistant only</b> (the default in most SFT
            libraries) every assistant reply <i>and its end-of-turn token</i> is trained, so the model learns both what to
            say and when to stop. <b>last turn</b> trains only the final reply (earlier replies act as context);{' '}
            <b>all tokens</b> is plain language-model training on the whole document.
          </p>
          <p>Token counts are rough (one per word, digit or symbol) — a real tokenizer would differ slightly.</p>
        </>
      }
    >
      <div className="widget-row" style={{ flexWrap: 'wrap', gap: 8 }}>
        <Segmented
          value={tpl}
          onChange={setTpl}
          options={[
            { value: 'chatml', label: 'ChatML' },
            { value: 'llama3', label: 'Llama 3' },
            { value: 'gemma', label: 'Gemma' },
          ]}
        />
        <Segmented
          value={mode}
          onChange={setMode}
          options={[
            { value: 'assistant', label: 'assistant only' },
            { value: 'last', label: 'last turn' },
            { value: 'all', label: 'all tokens' },
          ]}
        />
      </div>
      <div
        style={{
          fontFamily: 'var(--font-mono)',
          fontSize: 12.5,
          lineHeight: 1.9,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
          background: 'var(--surface-2)',
          border: '1px solid var(--border)',
          borderRadius: 8,
          padding: '10px 12px',
          margin: '10px 0',
        }}
      >
        {pieces.map((p, i) => {
          const on = isTrained(p, mode, lastAssistant);
          const col = p.role ? ROLE_COLOR[p.role] : 'var(--muted)';
          if (p.special)
            return (
              <span
                key={i}
                style={{
                  display: 'inline-block',
                  padding: '0 4px',
                  margin: '0 1px',
                  borderRadius: 4,
                  fontSize: 11,
                  lineHeight: 1.6,
                  border: `1px solid ${on ? 'var(--accent)' : 'var(--border-strong)'}`,
                  background: on ? 'var(--accent)' : 'var(--surface-3)',
                  color: on ? 'var(--surface)' : 'var(--text-2)',
                }}
              >
                {p.text}
              </span>
            );
          return (
            <span
              key={i}
              style={{
                color: p.part === 'header' ? col : on ? 'var(--text)' : 'var(--muted)',
                fontWeight: p.part === 'header' ? 600 : 400,
                background: on ? 'color-mix(in srgb, var(--accent) 22%, transparent)' : 'transparent',
                borderRadius: 3,
              }}
            >
              {p.text}
            </span>
          );
        })}
      </div>
      <div className="stats-row">
        <Stat k="tokens (rough)" v={total} />
        <Stat k="in the loss" v={`${trained} (${Math.round((trained / total) * 100)}%)`} color="var(--accent)" />
        <Stat k="special tokens" v={pieces.filter((p) => p.special).length} />
      </div>
      <p className="widget-caption">
        Notice that the assistant <i>header</i> is never trained — at inference time the server writes it for the model
        (“add_generation_prompt”) — but the end-of-turn token is. Gemma has no system role, so its template quietly
        glues the system text onto the first user message.
      </p>
    </Widget>
  );
}
