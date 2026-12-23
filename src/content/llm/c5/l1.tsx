import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { MinHashWidget } from '../../../widgets/llm/PretrainingMinHash';

export default function Lesson() {
  return (
    <>
      <p>
        Chapter 4 ended with a complete transformer whose loss sits at <M>{'\\ln V'}</M>: a randomly initialised function
        that knows nothing. Everything it will ever know about language, facts, code and arithmetic comes from one
        source — the <strong>pretraining corpus</strong>, the text it is trained to predict, token by token. This lesson is
        about that corpus: how big it is, where it comes from, and the surprisingly industrial pipeline that turns a raw
        crawl of the internet into something worth spending millions of GPU-hours on.
      </p>
      <p>
        The short version, which practitioners repeat constantly: <em>architecture changes give you a few percent; data
        quality gives you the model</em>. Two models with identical code and compute can differ enormously because one
        was fed a better-filtered, better-deduplicated, better-mixed corpus.
      </p>

      <h2>How much text is “trillions of tokens”?</h2>
      <p>Training sets have grown about 50× in five years:</p>
      <table>
        <thead>
          <tr>
            <th>model (year)</th>
            <th>parameters</th>
            <th>training tokens</th>
            <th>tokens per parameter</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>GPT-3 (2020)</td>
            <td>175 B</td>
            <td>300 B</td>
            <td>≈ 1.7</td>
          </tr>
          <tr>
            <td>Chinchilla (2022)</td>
            <td>70 B</td>
            <td>1.4 T</td>
            <td>20</td>
          </tr>
          <tr>
            <td>Llama 2 (2023)</td>
            <td>7–70 B</td>
            <td>2 T</td>
            <td>29–290</td>
          </tr>
          <tr>
            <td>Llama 3 (2024)</td>
            <td>8 B / 70 B / 405 B</td>
            <td>≈ 15 T</td>
            <td>1,875 / 214 / 37</td>
          </tr>
          <tr>
            <td>DeepSeek-V3 (2024, MoE)</td>
            <td>671 B total, 37 B active</td>
            <td>14.8 T</td>
            <td>≈ 400 per active param</td>
          </tr>
          <tr>
            <td>Qwen3 (2025)</td>
            <td>0.6–235 B</td>
            <td>≈ 36 T</td>
            <td>—</td>
          </tr>
        </tbody>
      </table>
      <p>
        To make 15 T tokens tangible: English averages about 0.75 words per token, so that is roughly 11 trillion words.
        At a brisk 300 words per minute, reading 8 hours a day, a person gets through about 144,000 words a day:
      </p>
      <MB>{'\\frac{11\\times10^{12}\\text{ words}}{1.44\\times10^{5}\\text{ words/day}} \\approx 7.6\\times10^{7}\\text{ days} \\approx 210{,}000\\text{ years}'}</MB>
      <p>
        On disk it is only about 60 TB of plain text (≈ 4 bytes per token) — a few hard drives. The hard part is not
        storing it; it is that there is not that much <em>good</em> text in the world, and finding it requires throwing
        away well over 90% of what you crawl.
      </p>
      <Callout kind="info" title="Why the last column keeps growing">
        Lesson 2 shows that for a fixed <em>training</em> budget the best model uses about 20 tokens per parameter. Modern
        small models are deliberately trained far past that point (Llama 3 8B saw ~1,875 tokens per parameter) because a
        smaller model is cheaper to serve forever after. That pushes demand for data even faster than model size grows —
        which is why “running out of data” is a live concern and why synthetic data matters (below).
      </Callout>
      <h2>Where the text comes from</h2>
      <p>Every large corpus is a blend of a few kinds of source:</p>
      <table>
        <thead>
          <tr>
            <th>source</th>
            <th>what it is</th>
            <th>why it is there</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>
              <strong>Web crawl</strong> (Common Crawl)
            </td>
            <td>
              A non-profit crawl of the public web since 2008, released as monthly snapshots of billions of pages
            </td>
            <td>Sheer volume and diversity: the bulk of almost every corpus</td>
          </tr>
          <tr>
            <td>
              <strong>Code</strong>
            </td>
            <td>Public repositories (e.g. The Stack), notebooks, issues, Q&amp;A sites</td>
            <td>Programming ability — and it measurably helps reasoning in general</td>
          </tr>
          <tr>
            <td>
              <strong>Math &amp; science</strong>
            </td>
            <td>arXiv papers, math web pages (e.g. OpenWebMath), textbooks</td>
            <td>Dense, careful, step-by-step reasoning</td>
          </tr>
          <tr>
            <td>
              <strong>Reference</strong>
            </td>
            <td>Wikipedia, books, encyclopedic sites</td>
            <td>High factual density, clean prose</td>
          </tr>
          <tr>
            <td>
              <strong>Multilingual</strong>
            </td>
            <td>Non-English web and documents</td>
            <td>Other languages (usually 5–15% of tokens)</td>
          </tr>
          <tr>
            <td>
              <strong>Synthetic</strong>
            </td>
            <td>Text generated or rewritten by earlier models</td>
            <td>Fill gaps (math, code, reasoning) and stretch limited high-quality data</td>
          </tr>
        </tbody>
      </table>
      <p>
        A raw web page is mostly not text you want: navigation menus, cookie banners, “related articles”, SEO spam,
        machine-generated product listings, error pages. A Common Crawl snapshot comes as WARC files (raw HTTP responses)
        and WET files (the crawler’s own text extraction). Modern pipelines start from WARC and run a better extractor
        (such as <code>trafilatura</code>), because the main-content extraction step alone noticeably changes model
        quality.
        <Help title="Why not just use the whole internet?">
          <p>
            Volume is not the bottleneck; signal is. The web has a long tail of low-value text: keyword lists, spam,
            auto-generated pages, boilerplate repeated across millions of sites. A model trained on it spends capacity
            and compute learning to predict junk.
          </p>
          <p>
            Hugging Face’s FineWeb project (2024) made this concrete. Starting from 96 Common Crawl snapshots, its
            pipeline kept about 15 T tokens; the educational subset <strong>FineWeb-Edu</strong>, filtered down to about
            1.3 T tokens, trains small models that beat ones trained on the full set on knowledge and reasoning
            benchmarks — with roughly a tenth of the data. Throwing away 90% of the text made the model{' '}
            <em>better</em>.
          </p>
        </Help>
      </p>
      <h2>The filtering pipeline</h2>
      <p>
        Pipelines differ in detail (RefinedWeb, FineWeb, DCLM, the Llama and Qwen reports), but they all apply roughly
        the same stages, cheapest first, so that expensive steps only see text that survived the cheap ones:
      </p>
      <ol>
        <li>
          <strong>URL filtering</strong> — blocklists of adult, malware and spam domains.
        </li>
        <li>
          <strong>Text extraction</strong> — strip HTML, keep the main content.
        </li>
        <li>
          <strong>Language identification</strong> — a fastText classifier labels each document; keep the target
          languages above a confidence threshold (e.g. 0.65).
        </li>
        <li>
          <strong>Heuristic quality filters</strong> — simple rules on statistics of the text (below).
        </li>
        <li>
          <strong>Deduplication</strong> — exact and near-duplicate removal (next section).
        </li>
        <li>
          <strong>Model-based quality filtering</strong> — a learned classifier scores “how useful is this to learn
          from?”.
        </li>
        <li>
          <strong>Safety and privacy</strong> — remove personal data (emails, phone numbers, IPs), toxic content.
        </li>
        <li>
          <strong>Decontamination</strong> — remove documents that contain benchmark test questions.
        </li>
      </ol>

      <h3>Heuristic filters</h3>
      <p>
        DeepMind’s Gopher paper (2021) published a set of rules that most pipelines still use in some form. A document is
        dropped if, for example:
      </p>
      <ul>
        <li>it has fewer than 50 or more than 100,000 words;</li>
        <li>its mean word length is outside 3–10 characters (keyword soup, or base64 blobs);</li>
        <li>
          the ratio of <code>#</code> or “…” to words exceeds 0.1;
        </li>
        <li>more than 90% of lines start with a bullet, or more than 30% end with an ellipsis (link lists, teasers);</li>
        <li>fewer than 80% of words contain a letter;</li>
        <li>
          it contains fewer than two common English stop words (<em>the, be, to, of, and, that, have, with</em>) — real
          prose is full of them; spam and tables are not.
        </li>
      </ul>
      <p>
        Other rule sets (C4, FineWeb) add line-level rules: drop lines that do not end in punctuation, lines containing
        “javascript” or “cookie policy”, documents with too many duplicated lines or n-grams. None of these is clever, but
        together they cheaply remove a large fraction of junk. Try the rules on a few documents:
      </p>
      <PyRunner
        title="Gopher-style quality rules"
        code={`
          import re

          STOP = {"the", "be", "to", "of", "and", "that", "have", "with"}

          def gopher_filter(doc):
              """Return None if the document passes, else the reason it fails."""
              words = doc.split()
              n = len(words)
              if not 50 <= n <= 100_000:
                  return f"word count {n}"
              mean_len = sum(len(w) for w in words) / n
              if not 3 <= mean_len <= 10:
                  return f"mean word length {mean_len:.1f}"
              if (doc.count("#") + doc.count("...")) / n > 0.1:
                  return "too many symbols"
              lines = [l for l in doc.splitlines() if l.strip()]
              if sum(l.lstrip().startswith(("-", "*", "•")) for l in lines) > 0.9 * len(lines):
                  return "mostly bullets"
              if sum(bool(re.search("[a-zA-Z]", w)) for w in words) < 0.8 * n:
                  return "too few alphabetic words"
              if len(STOP & {w.lower().strip(".,") for w in words}) < 2:
                  return "fewer than 2 stop words"
              return None

          prose = ("The transformer was introduced in 2017 as a model for translation. "
                   "It replaced recurrence with attention, which lets every token look at every "
                   "other token in parallel. That change made it possible to train much larger "
                   "models on much more data, and it is the reason the architecture took over "
                   "language modelling, vision and speech within a few years of its publication.")
          seo = " ".join(["cheap", "flights", "london", "paris", "hotel", "deals", "best", "price"] * 10)
          links = "\\n".join(f"- Product number {i}: amazing quality item, buy now" for i in range(30))
          table = " ".join(str(1000 + 7 * i) for i in range(80))

          for name, doc in [("prose", prose), ("seo spam", seo), ("link list", links), ("numbers", table)]:
              print(f"{name:10s} ->", gopher_filter(doc) or "KEEP")
        `}
      />
      <Callout kind="warn" title="Filters have side effects">
        Rules encode a notion of “normal English prose”, and they quietly remove other things: code, poetry, tables,
        dialects, non-Western formatting. A stop-word rule written for English deletes every non-English page. This is
        why code and math come from dedicated pipelines with their own rules, and why the mix (below) is controlled
        explicitly rather than left to whatever survives the web filter.
      </Callout>
      <h2>Deduplication</h2>
      <p>
        The web is astonishingly repetitive: mirrored sites, syndicated news, license texts, templated pages, the same
        Stack Overflow answer scraped by a hundred clones. Duplicates hurt in three ways:
      </p>
      <ul>
        <li>
          <strong>Wasted compute</strong> — a document seen 1,000 times costs 1,000× the FLOPs and teaches almost nothing
          new after the first few.
        </li>
        <li>
          <strong>Memorisation</strong> — models regurgitate text they have seen many times verbatim (including
          personal data and copyrighted text), and spend capacity doing so.
        </li>
        <li>
          <strong>Contaminated evaluation</strong> — if a held-out document has copies in the training set, the
          “held-out” loss is a lie.
        </li>
      </ul>
      <p>
        <strong>Exact</strong> duplicates are easy: hash each document (or each line or paragraph) and keep one per
        hash. The hard part is <strong>near</strong>-duplicates — the same article with a different header, date or
        footer. Comparing every pair is hopeless: a billion documents means <M>{'5\\times10^{17}'}</M> pairs. The
        standard solution is <strong>MinHash</strong> with <strong>locality-sensitive hashing</strong> (LSH).
      </p>

      <h3>Step 1: documents as sets of shingles</h3>
      <p>
        Turn each document into the set of its overlapping word <M>k</M>-grams (“shingles”; FineWeb uses <M>k=5</M>).
        Similarity of documents <M>A</M> and <M>B</M> is the <strong>Jaccard index</strong> of their shingle sets:
      </p>
      <MB>{'J(A,B) = \\frac{|A \\cap B|}{|A \\cup B|}'}</MB>

      <h3>Step 2: MinHash signatures</h3>
      <p>
        Pick a random hash function <M>h</M>, apply it to every shingle of a document and keep only the minimum. The key
        fact:
      </p>
      <MB>{'P\\big[\\min h(A) = \\min h(B)\\big] = J(A,B)'}</MB>
      <p>
        Why: the overall minimum over <M>{'A \\cup B'}</M> lands on a uniformly random element of the union; the two
        minima agree exactly when that element is in the intersection. With <M>n</M> independent hash functions, a
        document becomes a fixed-length <strong>signature</strong> of <M>n</M> integers, and the fraction of matching
        slots estimates <M>J</M> with standard error <M>{'\\sqrt{J(1-J)/n}'}</M> — no matter how long the documents
        are.
      </p>
      <MinHashWidget />
      <p>
        Try the presets. A copied news story with changed boilerplate keeps a high Jaccard index; a genuine paraphrase
        shares almost no 3-word shingles even though it means the same thing. MinHash deduplication catches copies, not
        ideas — which is what you want: two articles about the same event are both valuable.
      </p>

      <h3>Step 3: banding (LSH), so you never compare all pairs</h3>
      <p>
        Split each signature into <M>b</M> bands of <M>r</M> values. Hash each band into a bucket; two documents become{' '}
        <em>candidates</em> if they collide in at least one band. A band matches with probability <M>{'s^r'}</M> for
        documents with Jaccard similarity <M>s</M>, so
      </p>
      <MB>{'P(\\text{candidate}) = 1 - (1 - s^{r})^{b}'}</MB>
      <p>
        This is an S-shaped curve whose steep part sits near <M>{'(1/b)^{1/r}'}</M>. FineWeb uses 112 hash functions as{' '}
        <M>{'b=14'}</M> bands of <M>{'r=8'}</M>, targeting documents that are at least ~75% similar:
      </p>
      <table>
        <thead>
          <tr>
            <th>Jaccard similarity s</th>
            <th>0.5</th>
            <th>0.6</th>
            <th>0.7</th>
            <th>0.75</th>
            <th>0.8</th>
            <th>0.9</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>P(flagged), b=14, r=8</td>
            <td>5%</td>
            <td>21%</td>
            <td>56%</td>
            <td>77%</td>
            <td>92%</td>
            <td>99.96%</td>
          </tr>
        </tbody>
      </table>
      <p>
        Work through one cell: at <M>{'s=0.8'}</M>, one band matches with probability <M>{'0.8^8 = 0.168'}</M>; all 14
        bands miss with probability <M>{'(1-0.168)^{14} = 0.077'}</M>; so the pair is flagged 92% of the time. The cost is
        linear: each document is hashed into 14 buckets, and only documents sharing a bucket are ever compared. Within
        each cluster of candidates, one document is kept.
        <Help title="Surprises from real deduplication">
          <p>
            <strong>More is not always better.</strong> FineWeb found that deduplicating across all 96 snapshots at once
            removed so much that the survivors of old snapshots were disproportionately low-quality pages (good pages
            had copies in later crawls and were removed). Deduplicating <em>within</em> each snapshot worked better.
          </p>
          <p>
            <strong>Granularity matters.</strong> Besides document-level MinHash, pipelines remove repeated lines and
            paragraphs (boilerplate) and exact substrings of, say, 50+ tokens using suffix arrays (Lee et al., 2022). The
            latter alone reduced verbatim memorisation roughly tenfold in their experiments.
          </p>
          <p>
            <strong>Repetition is not always bad.</strong> Muennighoff et al. (2023) found that repeating a{' '}
            <em>good</em> dataset for up to about 4 epochs is almost as useful as fresh data; the value of further
            repetitions then decays quickly. Duplicates are harmful mainly because they are uncontrolled: thousands of
            copies of junk, not four copies of Wikipedia.
          </p>
        </Help>
      </p>
      <h2>Model-based quality filtering</h2>
      <p>
        Heuristics remove obvious junk but cannot tell a mediocre forum post from a clear explanation. Since 2024 the
        biggest quality gains have come from <strong>learned classifiers</strong>:
      </p>
      <ul>
        <li>
          <strong>FineWeb-Edu</strong>: Llama-3-70B-Instruct rated ~450,000 web pages for educational value on a 0–5
          scale; a small classifier trained on those ratings then scored all 15 T tokens, and pages scoring ≥ 3 were kept.
        </li>
        <li>
          <strong>DCLM</strong> (DataComp-LM): a fastText classifier trained to tell instruction-style and
          “explain like I’m five” answers (positives) from random web text (negatives). Despite its crudeness it was the
          best filter in a large controlled comparison.
        </li>
        <li>
          <strong>Llama 3</strong> used Llama 2 to label training data for quality classifiers, plus dedicated
          classifiers for code and math-heavy pages.
        </li>
      </ul>
      <p>
        The pattern is “use an expensive model to label a small sample, train a cheap model to label everything” —
        running a 70 B model over billions of pages would cost more than training the target model. The classifiers are
        typically a fastText or small BERT-style model that processes thousands of documents per second per CPU core.
      </p>
      <Code lang="python" title="Sketch: a classifier-based quality filter">{`
        # 1. Label a small sample with a strong LLM (expensive, done once)
        sample = random.sample(web_docs, 500_000)
        labels = [llm_rate(doc, rubric="educational value 0-5") for doc in sample]

        # 2. Train a cheap classifier on (doc, label)
        clf = train_regressor(embed(sample), labels)     # e.g. linear head on a small encoder

        # 3. Score the whole crawl (cheap, parallel) and keep the top slice
        keep = [doc for doc in web_docs if clf.predict(embed(doc)) >= 3]
      `}</Code>
      <Callout kind="warn" title="Goodhart lurks here too">
        A classifier tuned to “educational” text boosts knowledge benchmarks (MMLU, ARC) but can hurt other things —
        casual conversation, creative writing, diversity of topics. Teams therefore filter with several classifiers
        and blend their outputs with less-filtered data, and they evaluate each data change by actually training small
        “ablation” models (e.g. 1–2 B parameters on tens of billions of tokens) and comparing benchmark curves.
      </Callout>

      <h2>The data mix</h2>
      <p>
        After filtering, you have several pools of very different size and quality. The <strong>mixture weights</strong>{' '}
        decide what fraction of training tokens each pool supplies — so a small, valuable pool can be seen several times
        while a huge pool is only partly used. GPT-3’s published mix shows the idea:
      </p>
      <table>
        <thead>
          <tr>
            <th>pool</th>
            <th>size (tokens)</th>
            <th>share of training</th>
            <th>epochs over 300 B tokens</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Common Crawl (filtered)</td>
            <td>410 B</td>
            <td>60%</td>
            <td>0.44</td>
          </tr>
          <tr>
            <td>WebText2</td>
            <td>19 B</td>
            <td>22%</td>
            <td>2.9</td>
          </tr>
          <tr>
            <td>Books1</td>
            <td>12 B</td>
            <td>8%</td>
            <td>1.9</td>
          </tr>
          <tr>
            <td>Books2</td>
            <td>55 B</td>
            <td>8%</td>
            <td>0.43</td>
          </tr>
          <tr>
            <td>Wikipedia</td>
            <td>3 B</td>
            <td>3%</td>
            <td>3.4</td>
          </tr>
        </tbody>
      </table>
      <p>
        Check one row: Wikipedia supplies 3% of 300 B = 9 B tokens from a 3 B-token pool, about three passes (the table’s
        3.4 reflects unrounded weights). Common Crawl supplies 180 B of its 410 B tokens, so more than half of it is never
        seen.
      </p>
      <p>
        Modern mixes are tuned with ablations or small proxy models rather than intuition. Llama 3’s final mix was
        roughly <strong>50% general knowledge, 25% math and reasoning, 17% code and 8% multilingual</strong> — far more
        math and code than their natural share of the web, because those tokens are disproportionately useful for
        reasoning.
      </p>

      <h3>Curriculum and annealing</h3>
      <p>
        The mix need not be constant. A now-standard trick is <strong>annealing</strong>: during the final stretch of
        training, while the learning rate decays to zero (chapter 1’s schedule), upweight the highest-quality data —
        curated math, code, textbooks, instruction-like text. Llama 3 did this on its final tokens; many 2025 reports
        describe a multi-stage schedule (broad web → higher-quality mix → long-context data). Because a low learning rate
        makes the last updates “stick” without large swings, the end of training is where scarce high-quality tokens
        give the most benefit.
      </p>
      <h2>Synthetic data</h2>
      <p>
        When natural high-quality text runs short, generate more. Common forms, roughly in order of how safe they are:
      </p>
      <ul>
        <li>
          <strong>Rephrasing</strong>: have a model rewrite existing web pages as clean, well-structured text (e.g. in a
          “Wikipedia style” or as Q&amp;A). The facts come from the original; the model only improves the form. This lets a
          scarce pool be “repeated” many times without being literally identical.
        </li>
        <li>
          <strong>Textbook-style generation</strong>: Microsoft’s phi models showed small models trained heavily on
          synthetic “textbooks and exercises” punch far above their size on reasoning benchmarks.
        </li>
        <li>
          <strong>Verified synthetic data</strong>: generated math solutions or code kept only if the answer checks out or
          the tests pass — the same idea as reinforcement learning with verifiable rewards in chapter 9.
        </li>
      </ul>
      <p>
        The risk is <strong>model collapse</strong>: training recursively on a model’s own unfiltered outputs narrows
        the distribution — rare phrasings and facts disappear generation after generation. Grounding synthetic data in
        real documents or verifiers, and mixing it with natural text, keeps that in check.
      </p>

      <h2>Decontamination and tokenizing</h2>
      <p>
        Benchmarks leak onto the web: test questions appear in blog posts, GitHub repos and forum threads. If they end up
        in the training set, the benchmark measures memory, not ability. Pipelines therefore search the corpus for long
        n-gram overlaps with every evaluation set (GPT-3 used 13-grams) and drop or report the matches. This is
        imperfect — paraphrased or translated test items slip through — which is one reason chapter 11 treats public
        benchmark numbers with some caution.
      </p>
      <p>
        Finally the cleaned text is tokenized with the model’s BPE tokenizer (chapter 2), documents are joined with an
        end-of-text token, and the stream is cut into fixed-length training sequences (e.g. 8,192 tokens). Sequences
        are shuffled and sharded so that thousands of GPUs can each read their own slice.
        <Help title="Packing documents into sequences">
          <p>
            Most documents are much shorter than the context length, so many are <strong>packed</strong> into one
            sequence: <code>doc1 &lt;eot&gt; doc2 &lt;eot&gt; doc3 …</code>. Without care, tokens of doc 3 can attend to
            unrelated doc 1. Many recent runs use a <strong>document mask</strong> (block-diagonal causal mask) so that
            attention stays within each document; Llama 3 did this for its long sequences.
          </p>
          <p>
            Long-context ability needs long documents (books, code repositories, long PDFs), which are rare. That is why
            context is usually extended in a separate late stage with upsampled long documents (chapter 7).
          </p>
        </Help>
      </p>

      <h2>Summary</h2>
      <ul>
        <li>
          Frontier pretraining uses 15–36 T tokens; a 15 T corpus is ~60 TB of text, ~200,000 human reading-years.
        </li>
        <li>
          Pipeline: URL filter → extraction → language ID → heuristic rules → deduplication → classifier-based quality
          filter → PII/toxicity removal → decontamination → tokenize and pack.
        </li>
        <li>
          Near-duplicates are found with MinHash (<M>{'P[\\text{min-hashes match}] = J'}</M>) plus LSH banding (
          <M>{'1-(1-s^r)^b'}</M>), which is linear in the number of documents.
        </li>
        <li>
          Learned quality classifiers (FineWeb-Edu, DCLM) are the biggest recent lever: discarding ~90% of web text can
          improve the model.
        </li>
        <li>
          Mixture weights upsample small, valuable pools (math, code, reference); the end of training anneals on the
          best data; synthetic data stretches scarce sources.
        </li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'Two documents have Jaccard similarity 0.6 over their shingle sets. For a single random hash function, what is the probability that their MinHash values are equal?',
    options: ['0.6', '0.36', '0.4', 'It depends on the document lengths'],
    answer: 0,
    explain:
      'The minimum over $A \\cup B$ is a uniformly random element of the union; the two minima match exactly when it lies in $A \\cap B$, which happens with probability $|A \\cap B|/|A \\cup B| = J$, regardless of length.',
  },
  {
    type: 'mcq',
    prompt: 'An LSH setup uses $b = 20$ bands of $r = 5$ rows. Roughly what is the probability that two documents with Jaccard similarity 0.5 become candidates?',
    options: ['≈ 47%', '≈ 3%', '≈ 97%', '≈ 50%'],
    answer: 0,
    explain: 'One band matches with $0.5^5 = 1/32 \\approx 0.031$. All 20 miss with $(1 - 0.031)^{20} \\approx 0.53$, so $P \\approx 0.47$.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** reasons pretraining pipelines remove near-duplicate documents.',
    options: [
      'Repeated documents waste compute while teaching little new',
      'Heavily repeated text is memorised and regurgitated verbatim',
      'Copies of held-out or benchmark text make evaluations look better than they are',
      'Transformers cannot process two identical sequences in the same batch',
    ],
    answer: [0, 1, 2],
    explain: 'Compute waste, memorisation and evaluation contamination are the classic three. Identical sequences in a batch are no problem for the model itself.',
  },
  {
    type: 'mcq',
    prompt: 'A data mix gives a 5 B-token math pool a 10% share of a 100 B-token training run. How many times is the math pool seen?',
    options: ['2 epochs', '0.5 epochs', '10 epochs', '20 epochs'],
    answer: 0,
    explain: '10% of 100 B = 10 B tokens drawn from a 5 B-token pool, i.e. two passes. Small, valuable pools are deliberately upsampled like this; up to ~4 epochs costs little.',
  },
  {
    type: 'mcq',
    prompt: 'Why do teams train a small classifier on LLM-labelled examples instead of asking the LLM to rate every web page?',
    options: [
      'Running a large LLM over billions of pages would cost more than training the target model; a cheap classifier generalises the labels',
      'LLMs cannot judge text quality',
      'Classifiers are always more accurate than the LLM that labelled their data',
      'Web pages are too long for any LLM context window',
    ],
    answer: 0,
    explain: 'The LLM labels a few hundred thousand documents once; a fastText or small encoder model then scores the whole crawl at thousands of documents per second per core.',
  },
];
