import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { BpeStepperWidget } from '../../../widgets/llm/Tokens';
import { LanguageModelingBytesWidget } from '../../../widgets/llm/LanguageModelingBytes';

export default function Lesson() {
  return (
    <>
      <p>
        A neural network only understands numbers, so before a model can read a single word, text has to be cut into
        pieces and each piece given an integer id. Those pieces are <strong>tokens</strong>, and the program that does the
        cutting is the <strong>tokenizer</strong>. Every number you will meet later in this track — context length,
        tokens per second, price per million tokens, training-set size — is counted in tokens. Tokenization also explains a
        surprising number of LLM quirks: why models miscount the letters in “strawberry”, why arithmetic used to be shaky,
        and why the same paragraph is cheaper in English than in Hindi.
      </p>

      <h2>The trade-off: characters, words or something in between?</h2>
      <p>
        There are two obvious ways to turn text into ids, and both are bad.
      </p>
      <ul>
        <li>
          <strong>Characters</strong> (or bytes): a tiny vocabulary and no unknown words, but sequences become very long.
          A 300-word page is about 1,800 characters. As you will see in chapter 3, attention costs grow with the{' '}
          <em>square</em> of the sequence length, and generation produces one token per forward pass — so 4× more tokens
          means roughly 4× slower generation and a 4× smaller effective context window.
        </li>
        <li>
          <strong>Whole words</strong>: short sequences, but the vocabulary explodes (English alone has hundreds of
          thousands of word forms, plus names, typos, code identifiers, URLs, other languages). Any word not in the list
          becomes an <code>&lt;unk&gt;</code> token and its information is lost. And the model can’t see that{' '}
          <i>run</i>, <i>runs</i> and <i>running</i> share a stem.
        </li>
      </ul>
      <p>
        <strong>Sub-word tokenization</strong> is the compromise every modern LLM uses: frequent words get a single token
        (<code>" the"</code>, <code>" because"</code>), rarer words are assembled from a few frequent pieces (
        <code>" token" + "ization"</code>), and anything at all — emoji, Klingon, binary junk — can still be spelled out
        from single bytes as a last resort.
      </p>
      <table>
        <thead>
          <tr>
            <th>Scheme</th>
            <th>Vocabulary</th>
            <th>Tokens for a 300-word English page</th>
            <th>Unknown inputs?</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Bytes</td>
            <td>256</td>
            <td>≈ 1,800</td>
            <td>never</td>
          </tr>
          <tr>
            <td>Words</td>
            <td>500k+ and still incomplete</td>
            <td>≈ 350 (words + punctuation)</td>
            <td>often</td>
          </tr>
          <tr>
            <td>Byte-level BPE (GPT-4, Llama 3)</td>
            <td>100k–200k</td>
            <td>≈ 400</td>
            <td>never</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="tip" title="Rules of thumb worth memorising">
        For English text and a modern 100k+ vocabulary: <strong>1 token ≈ 4 characters ≈ 0.75 words</strong>, so 1,000
        tokens ≈ 750 words ≈ 1.5 pages. Code is a little denser in tokens; most non-Latin scripts cost noticeably more
        tokens for the same content.
      </Callout>

      <h2>Step zero: text is bytes</h2>
      <p>
        Computers store text as <strong>Unicode</strong> code points encoded in <strong>UTF-8</strong>: ASCII characters
        take one byte, accented Latin, Greek or Cyrillic letters two, most Chinese and Japanese characters three, emoji
        four. Modern tokenizers are <strong>byte-level</strong>: they start from the 256 possible byte values as their
        base alphabet. That one decision guarantees every possible string can be encoded — there is no{' '}
        <code>&lt;unk&gt;</code> ever.
      </p>
      <LanguageModelingBytesWidget />
      <Help title="Why not start from Unicode characters instead of bytes?">
        <p>
          Unicode has about 150,000 assigned characters. Putting all of them into the base vocabulary would waste most of
          the token budget on characters that almost never occur, and new characters (and emoji) keep being added.
          Starting from bytes keeps the base alphabet at exactly 256 and lets the training data decide which multi-byte
          characters deserve their own token. Common characters like <code>é</code> or <code>的</code> get merged into
          single tokens early; a rare CJK character is simply spelled with its three bytes.
        </p>
        <p>
          The price: a token can now be a <em>fragment</em> of a character (half of an emoji), so decoding token by token
          can produce invalid UTF-8 until the remaining bytes arrive. Streaming APIs buffer bytes for exactly this reason.
        </p>
      </Help>

      <h2>Byte-pair encoding: learning the vocabulary</h2>
      <p>
        <strong>Byte-pair encoding</strong> (BPE), originally a 1994 compression algorithm and adapted to neural
        translation by Sennrich et al. in 2016, builds the vocabulary bottom-up from a training corpus:
      </p>
      <ol>
        <li>Start with every word spelled as a sequence of base symbols (bytes).</li>
        <li>Count every <em>adjacent pair</em> of symbols across the corpus, weighted by word frequency.</li>
        <li>Merge the most frequent pair everywhere into a new symbol and record the merge rule.</li>
        <li>Repeat until the vocabulary reaches the target size (e.g. 256 + 99,744 merges ≈ 100k).</li>
      </ol>
      <p>
        The output is two things: the vocabulary (id ↔ byte string) and the <strong>ordered list of merges</strong>.
        Frequent strings end up as single tokens because their pairs keep winning the count.
      </p>

      <h3>Worked example</h3>
      <p>
        A toy corpus containing <i>low</i> 5 times, <i>lower</i> 2 times, <i>newest</i> 6 times and <i>widest</i> 3 times.
        Initially the pair counts include <code>e s</code>: 6 (newest) + 3 (widest) = 9, <code>s t</code>: 9,{' '}
        <code>w e</code>: 2 + 6 = 8, <code>l o</code>: 7, <code>o w</code>: 7, <code>n e</code>: 6 …
      </p>
      <table>
        <thead>
          <tr>
            <th>Merge</th>
            <th>Pair (count)</th>
            <th>Corpus afterwards</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>1</td><td><code>e + s</code> (9)</td><td><code>l o w · l o w e r · n e w es t · w i d es t</code></td></tr>
          <tr><td>2</td><td><code>es + t</code> (9)</td><td><code>l o w · l o w e r · n e w est · w i d est</code></td></tr>
          <tr><td>3</td><td><code>l + o</code> (7)</td><td><code>lo w · lo w e r · n e w est · w i d est</code></td></tr>
          <tr><td>4</td><td><code>lo + w</code> (7)</td><td><code>low · low e r · n e w est · w i d est</code></td></tr>
          <tr><td>5</td><td><code>n + e</code> (6)</td><td><code>low · low e r · ne w est · w i d est</code></td></tr>
          <tr><td>6</td><td><code>ne + w</code> (6)</td><td><code>low · low e r · new est · w i d est</code></td></tr>
          <tr><td>7</td><td><code>new + est</code> (6)</td><td><code>low · low e r · newest · w i d est</code></td></tr>
        </tbody>
      </table>
      <p>
        After seven merges the tokenizer has discovered the stem <code>low</code>, the suffix <code>est</code> and the
        whole word <code>newest</code>. Now an <em>unseen</em> word like <i>lowest</i> encodes as{' '}
        <code>low + est</code> — two meaningful pieces — and <i>slow</i> as <code>s + low</code>. That generalisation to
        new words is the whole point.
      </p>
      <BpeStepperWidget />

      <h2>Encoding new text</h2>
      <p>
        Training produced an ordered merge list. To encode a new string, the tokenizer spells it as bytes and then applies
        merges by <strong>priority</strong>: among all adjacent pairs currently present, it merges the one whose rule was
        learned <em>earliest</em>, and repeats until no learned pair remains. Finally each resulting byte string is
        looked up to get its integer id. Decoding is trivial: concatenate the byte strings of the ids and decode UTF-8.
      </p>
      <PyRunner
        code={`
          from collections import Counter

          corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
          words = {w: list(w) for w in corpus}          # word -> current symbols

          def pair_counts():
              c = Counter()
              for w, syms in words.items():
                  for a, b in zip(syms, syms[1:]):
                      c[a, b] += corpus[w]
              return c

          merges = []
          for step in range(7):
              (a, b), n = max(pair_counts().items(), key=lambda kv: kv[1])
              merges.append((a, b))
              for w, syms in words.items():
                  out, i = [], 0
                  while i < len(syms):
                      if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                          out.append(a + b); i += 2
                      else:
                          out.append(syms[i]); i += 1
                  words[w] = out
              print(f"merge {step+1}: {a!r} + {b!r} (x{n})  ", " ".join("|".join(s) for s in words.values()))

          def encode(word):
              """Apply the learned merges in the order they were learned."""
              syms = list(word)
              for a, b in merges:
                  i = 0
                  while i < len(syms) - 1:
                      if syms[i] == a and syms[i + 1] == b:
                          syms[i:i + 2] = [a + b]
                      else:
                          i += 1
              return syms

          for w in ["lowest", "newer", "slow", "widen"]:
              print(w, "->", encode(w))
        `}
      />
      <p>
        Try adding <code>"slowest": 4</code> to the corpus or raising the number of merges, and watch which pieces appear.
        Production tokenizers (OpenAI’s <code>tiktoken</code>, Hugging Face <code>tokenizers</code>) implement exactly
        this logic in Rust, with a priority queue so encoding is fast.
      </p>

      <h3>Pre-tokenization: where merges are not allowed</h3>
      <p>
        Before BPE runs, text is split into chunks with a regular expression, and merges never cross chunk boundaries.
        GPT-style splitters keep a word together with its <strong>leading space</strong>, separate punctuation, and limit
        digit runs. That is why <code>" the"</code> (with a space) and <code>"the"</code> (at the start of a line) are
        two different tokens, and why you never see a token like <code>"t. A"</code>.
      </p>
      <Code lang="python" title="Pre-tokenization (simplified from the GPT-4 / Llama 3 pattern)">{`
        import regex  # the 'regex' package supports \\p{L} (letters) and \\p{N} (digits)

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+|\\s+"""
        regex.findall(PAT, "It's 2026, and 12345 tokens!")
        # ['It', "'s", ' 202', '6', ',', ' and', ' 123', '45', ' tokens', '!']
      `}</Code>
      <p>
        The <code>{'\\p{N}{1,3}'}</code> part means numbers are chopped into groups of at most three digits, so the model
        sees a small, regular set of digit-group tokens. GPT-2 had no such limit, so frequent numbers like years became
        single tokens while similar numbers were split at arbitrary places — terrible for learning arithmetic. (The real
        GPT-4 pattern attaches no space to digits, so it gives <code>" "</code>, <code>"123"</code>, <code>"45"</code>{' '}
        for “ 12345”.) Llama 1 and 2 went further and split every digit individually.
      </p>

      <h2>Special tokens</h2>
      <p>
        Besides the learned byte strings, every vocabulary reserves a few <strong>special tokens</strong> that never come
        out of ordinary text: a beginning-of-sequence marker (Llama 3’s <code>&lt;|begin_of_text|&gt;</code>),
        end-of-text (<code>&lt;|endoftext|&gt;</code> in GPT-2, used to separate documents during training), and — after
        post-training (chapter 9) — chat-structure tokens such as <code>&lt;|start_header_id|&gt;</code> or{' '}
        <code>[INST]</code>, tool-call markers and “thinking” delimiters. Because they can’t be produced by encoding user
        text, a user can’t fake them by typing the same characters — at least when the serving code encodes user input
        with special-token parsing switched off.
      </p>

      <h2>Choosing the vocabulary size</h2>
      <p>
        Vocabulary size <M>V</M> is a real design decision. Bigger vocabularies make sequences shorter (cheaper attention,
        more text per context window, faster generation) and serve more languages fairly — but every token needs a row
        in the embedding matrix and a column in the output layer (next lesson), rare tokens get few training updates, and
        the output softmax over <M>V</M> entries gets more expensive.
      </p>
      <table>
        <thead>
          <tr>
            <th>Model / tokenizer</th>
            <th>Vocabulary</th>
            <th>Notes</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>GPT-2 (2019)</td><td>50,257</td><td>256 bytes + 50,000 merges + <code>&lt;|endoftext|&gt;</code></td></tr>
          <tr><td>Llama 2 (2023)</td><td>32,000</td><td>SentencePiece BPE, digits split individually</td></tr>
          <tr><td>GPT-4 (<code>cl100k_base</code>)</td><td>≈ 100k</td><td>byte-level BPE, digit groups ≤ 3</td></tr>
          <tr><td>Llama 3 (2024)</td><td>128,256</td><td>tiktoken-style; ≈ 15% fewer tokens than Llama 2 on the same text</td></tr>
          <tr><td>GPT-4o (<code>o200k_base</code>)</td><td>≈ 200k</td><td>much better coverage of non-English scripts</td></tr>
          <tr><td>Gemma 2 / 3</td><td>256k / 262k</td><td>very multilingual; the embedding table is a big share of the small models</td></tr>
        </tbody>
      </table>
      <p>
        The trend is clear: vocabularies grew from 32k to 128k–256k between 2023 and 2025, mainly to compress
        multilingual text and code better. A vocabulary is frozen once pretraining starts — changing it means retraining
        (or at least surgery on) the embedding layers, which is why model families keep one tokenizer across sizes.
      </p>
      <Help title="BPE vs WordPiece vs Unigram vs SentencePiece">
        <p>
          <strong>WordPiece</strong> (BERT) is BPE with a different merge score: instead of raw pair frequency it picks the
          pair that most increases the likelihood of the training data, roughly{' '}
          <M>{'\\text{count}(ab) / (\\text{count}(a)\\,\\text{count}(b))'}</M>.
        </p>
        <p>
          <strong>Unigram LM</strong> (T5, many multilingual models) works top-down: start from a huge candidate vocabulary,
          fit a probability to each piece, and repeatedly prune the pieces whose removal hurts likelihood least. Encoding
          picks the most probable segmentation with dynamic programming.
        </p>
        <p>
          <strong>SentencePiece</strong> is a library, not an algorithm: it implements both BPE and Unigram, treats the
          input as a raw stream (spaces become the visible symbol <code>▁</code>) and can fall back to bytes. Llama 1/2 and
          Mistral’s early models used it; Llama 3 and Mistral’s later “Tekken” tokenizer switched to tiktoken-style
          byte-level BPE.
        </p>
      </Help>

      <h2>Quirks that come from tokenization</h2>
      <p>
        Many “LLMs are dumb at X” stories are really “the model never sees X directly” stories. The model receives
        integer ids, not letters.
      </p>
      <ul>
        <li>
          <strong>Spelling and counting letters.</strong> <i>strawberry</i> might be the tokens <code>str</code>,{' '}
          <code>aw</code>, <code>berry</code>. To count the r’s the model must have <em>memorised</em> the spelling of each
          token — information only indirectly present in training data. Reasoning models get around it by spelling the word
          out first, one letter per token.
        </li>
        <li>
          <strong>Arithmetic.</strong> Without consistent digit splitting, <i>1234</i> and <i>1235</i> may be tokenized in
          completely different ways, so column-wise addition has no consistent structure to latch onto.
        </li>
        <li>
          <strong>Unequal cost across languages.</strong> A sentence in Hindi, Burmese or Amharic can take 3–10× as many
          tokens as its English translation with an English-heavy tokenizer: slower, more expensive and a shorter effective
          context for those users.
        </li>
        <li>
          <strong>Trailing spaces and prompt boundaries.</strong> Ending a prompt with a space forces the model to continue
          after a lone <code>" "</code> token, which is rare in training data (words carry their own leading space), so
          completions get worse.
        </li>
        <li>
          <strong>Glitch tokens.</strong> GPT-2/3’s tokenizer was trained on different data than the model, leaving tokens
          such as <code>" SolidGoldMagikarp"</code> (a Reddit username) that almost never appeared in the model’s training
          data. Their embeddings stayed nearly untrained and produced bizarre outputs when prompted.
        </li>
      </ul>
      <Callout kind="warn" title="Count tokens with the model’s own tokenizer">
        Context limits, prices and throughput numbers (“22 tokens/s”) are per token of <em>that model’s</em> tokenizer. The
        same document can be 1,000 tokens for one model and 1,300 for another, so tokens/s and $/M tokens are only
        comparable between models that share a tokenizer — or after converting to characters or words.
      </Callout>

      <h2>Summary</h2>
      <ul>
        <li>Text → UTF-8 bytes → pre-tokenized chunks → BPE merges → integer ids. Decoding reverses it exactly.</li>
        <li>BPE learns an ordered merge list by repeatedly fusing the most frequent adjacent pair.</li>
        <li>Byte-level base alphabet ⇒ no unknown tokens. Vocabulary sizes of 2025-era models: 128k–260k.</li>
        <li>1 token ≈ 4 English characters ≈ 0.75 words; other scripts and languages usually cost more.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A BPE tokenizer is being trained. Which pair does it merge next?',
    options: [
      'The adjacent pair of current symbols that occurs most often in the training corpus',
      'The pair that makes the longest new token',
      'The two least frequent symbols, to get rid of rare ones',
      'A pair chosen so that every word becomes a single token',
    ],
    answer: 0,
    explain:
      'BPE is greedy on frequency: count all adjacent symbol pairs (weighted by how often each word occurs), fuse the most frequent one everywhere, record the merge, repeat.',
  },
  {
    type: 'mcq',
    prompt: 'Why can a byte-level BPE tokenizer encode *any* string, including emoji and scripts it never saw in training?',
    options: [
      'Its base vocabulary contains all 256 byte values, so anything can be spelled byte by byte',
      'It maps unseen characters to an `<unk>` token',
      'It contains every Unicode character as a token',
      'It falls back to a character-level model',
    ],
    answer: 0,
    explain:
      'Every string is a sequence of UTF-8 bytes and all 256 bytes are tokens, so the worst case is one token per byte — never an unknown token.',
  },
  {
    type: 'mcq',
    prompt: 'Roughly how many tokens is a 3,000-word English report for a model with a ~128k vocabulary?',
    options: ['≈ 4,000', '≈ 750', '≈ 3,000 exactly', '≈ 18,000'],
    answer: 0,
    explain:
      'Rule of thumb: 1 token ≈ 0.75 English words, so 3,000 / 0.75 ≈ 4,000 tokens. 18,000 would be roughly the character (byte) count.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** genuine consequences of increasing the vocabulary size from 32k to 256k.',
    options: [
      'The same text becomes fewer tokens, so more fits in the context window',
      'The embedding and output matrices get larger',
      'Rare tokens receive fewer training updates each',
      'The model can now handle characters that were previously unknown',
    ],
    answer: [0, 1, 2],
    explain:
      'More merges ⇒ shorter sequences, but each token needs its own embedding row and output column, and the training signal is split over more tokens. A byte-level tokenizer could already encode everything, so no character was “unknown” before.',
  },
  {
    type: 'mcq',
    prompt: 'A model answers “2” when asked how many r’s are in “strawberry”. What is the most fundamental reason?',
    options: [
      'It sees a few multi-letter token ids, not individual letters, so it must recall each token’s spelling from memory',
      'Its vocabulary has no token for the letter r',
      'The softmax cannot output numbers above 2',
      'Counting requires a bigger context window',
    ],
    answer: 0,
    explain:
      'The word arrives as something like `str` + `aw` + `berry`. Letter-level facts about each token are only learned indirectly, which is why spelling the word out first (one letter per token) fixes it.',
  },
];
