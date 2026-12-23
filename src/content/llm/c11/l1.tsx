import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';

export default function Lesson() {
  return (
    <>
      <p>
        A trained model knows two kinds of things: what is baked into its weights during pretraining and post-training,
        and what is in its <strong>context window</strong> right now. The weights are frozen, expensive to change and
        always slightly out of date. The context is cheap, instant and exact — but limited in size, and every token in it
        costs compute and KV-cache memory. Almost everything people do when they “use” an LLM is about getting the right
        tokens into that window: writing good prompts, adding examples, and retrieving documents. This lesson treats all
        three as one engineering problem.
      </p>

      <h2>What the model actually sees</h2>
      <p>
        In chapter 9 (<em>Instruction tuning &amp; chat templates</em>) you saw that a “conversation” is just one long
        token sequence with special tokens marking the turns. An API call with a system message, two documents and a
        question becomes something like this after the template is applied:
      </p>
      <Code lang="text" title="One request, flattened by the chat template">{`
        <s>[SYSTEM_PROMPT]You are a support assistant for Acme. Answer only from the
        provided documents. If the answer is not there, say so.[/SYSTEM_PROMPT]
        [INST]<doc id="kb-114">Refunds are possible within 30 days ...</doc>
        <doc id="kb-207">Gift cards cannot be refunded ...</doc>
        Can I get my money back for a gift card I bought last week?[/INST]
      `}</Code>
      <p>
        The model does nothing special with any part of this. It runs the same forward pass as always (chapter 4,{' '}
        <em>The full decoder-only model</em>) and predicts the next token. Everything we call “prompting” works because
        post-training taught the model to treat the system part as rules, the documents as evidence and the last turn as
        the task. Three consequences follow directly from the mechanics you already know:
      </p>
      <ul>
        <li>
          <strong>Every input token is paid for.</strong> The prompt is processed in the <em>prefill</em> phase
          (chapter 6, <em>The KV cache, prefill &amp; decode</em>): compute grows with its length, and its keys and
          values stay in the KV cache for the whole answer. A 20,000-token prompt to a model with 160 KiB of KV cache per
          token occupies about 3 GiB before a single word is generated.
        </li>
        <li>
          <strong>Position and order matter.</strong> Attention can in principle look anywhere, but models are trained on
          documents where the most relevant text is usually near the question. Putting long material first and the
          question last is a reliable habit.
        </li>
        <li>
          <strong>Identical prefixes are reusable.</strong> If two requests start with the same tokens, their KV cache
          for that prefix is identical. Servers exploit this as <em>prompt caching</em> (or prefix caching): keep the
          stable part (system prompt, tool definitions, a big document) at the start and the varying part at the end.
        </li>
      </ul>
      <Help title="Why prompt caching is cheap to offer">
        <p>
          The KV entries of token <M>t</M> depend only on tokens <M>{'1 \\ldots t'}</M> because of the causal mask
          (chapter 3, <em>Multi-head causal self-attention</em>). So a server that has already prefilled “system prompt +
          manual” for one user can hand the same cached blocks to the next request that starts with exactly the same
          tokens. With paged KV memory (chapter 6, <em>Speculative decoding, MTP &amp; serving</em>) this is just
          sharing pages by reference.
        </p>
        <p>
          The catch is “exactly”: change one token near the start (a timestamp in the system prompt, a reordered tool
          list) and everything after it must be recomputed. Commercial APIs typically bill cached input tokens at a
          fraction of the normal price, which is why agent frameworks work hard to keep their prefixes stable.
        </p>
        <p>
          Hybrid models complicate the picture a little: a linear-attention layer (chapter 7) has no per-token cache,
          only a recurrent state, so a server must snapshot that state at the end of the shared prefix to reuse it.
        </p>
      </Help>

      <h2>Prompting is conditioning, not magic</h2>
      <p>
        A language model computes <M>{'p(\\text{answer} \\mid \\text{context})'}</M>. A prompt is simply a choice of
        context that shifts this distribution toward the answers you want. Seen that way, the techniques that reliably
        help are the ones that give the model information or remove ambiguity:
      </p>
      <table>
        <thead>
          <tr>
            <th>technique</th>
            <th>what it does to the distribution</th>
            <th>typical use</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>clear task + constraints in the system message</td>
            <td>removes ambiguity about format, audience and scope</td>
            <td>always</td>
          </tr>
          <tr>
            <td>few-shot examples</td>
            <td>shows the exact input → output mapping; the model continues the pattern (in-context learning)</td>
            <td>fixed formats, classification, extraction</td>
          </tr>
          <tr>
            <td>structured output (JSON schema, constrained decoding)</td>
            <td>masks tokens that would break the schema, so invalid outputs get probability zero</td>
            <td>anything a program parses</td>
          </tr>
          <tr>
            <td>asking for reasoning / setting reasoning effort</td>
            <td>spends more decode tokens before the answer (chapter 9, test-time compute)</td>
            <td>maths, code, multi-step problems</td>
          </tr>
          <tr>
            <td>supplying documents</td>
            <td>puts facts in context so the model copies instead of recalling</td>
            <td>anything factual, private or recent</td>
          </tr>
        </tbody>
      </table>
      <p>
        <strong>In-context learning</strong> deserves a moment, because it is surprising: the weights do not change, yet
        three examples of “review → sentiment” make the model noticeably better at the task. The mechanism is attention.
        So-called induction heads find an earlier occurrence of the current pattern and copy what followed it, and larger
        models learn to generalise this copying into “apply the mapping the examples demonstrate”. That is also why
        examples should look like the real inputs: the model imitates surface features (length, tone, label balance) as
        well as the intended rule.
      </p>
      <Callout kind="tip" title="Constrained decoding is the one hard guarantee">
        Instructions only make a JSON answer <em>likely</em>. Constrained decoding makes it <em>certain</em>: at each
        step the server sets the logits of every token that cannot continue a valid string to <M>{'-\\infty'}</M> before
        the softmax (chapter 6, <em>Decoding &amp; sampling</em>). The model still chooses among the allowed tokens, so
        the content is the model’s; only the syntax is enforced. Tool calling in the next lesson relies on exactly this.
      </Callout>

      <h2>Why not just paste everything? Long context and its limits</h2>
      <p>
        Mistral 5 advertises a 1M-token context window, roughly 750,000 English words or a medium-sized codebase. If the
        window is that big, why retrieve at all? Three reasons, in increasing order of importance:
      </p>
      <ol>
        <li>
          <strong>Cost.</strong> Prefill compute grows at least linearly with prompt length, and with full softmax
          attention quadratically. Even with the cheap attention of chapter 7, sending a million tokens per question
          costs real money and seconds to minutes of latency. Retrieving 5,000 relevant tokens is 200× cheaper.
        </li>
        <li>
          <strong>Memory.</strong> The KV cache scales with context. You will compute in the capstone that Mistral 5
          Nano needs about 10 GiB of cache at 1M tokens — and that is a model designed to make this small. A classic
          full-attention model of similar size would need over 100 GiB.
        </li>
        <li>
          <strong>Quality.</strong> A long window is not the same as using it well. The “lost in the middle” study (Liu
          et al., 2023) found that accuracy on multi-document QA was highest when the relevant document was at the start
          or end of the context and dropped when it sat in the middle. Newer models are much better at simple
          needle-in-a-haystack retrieval, but benchmarks such as RULER show that harder tasks over long inputs —
          aggregating, multi-hop reasoning — degrade well before the advertised limit. The <em>effective</em> context
          is usually smaller than the <em>maximum</em> context.
        </li>
      </ol>
      <p>
        So the practical rule: use long context when the task really needs the whole thing (summarise this contract,
        refactor this module) and retrieval when the answer lives in a small part of a large corpus.
      </p>

      <h2>Retrieval-augmented generation</h2>
      <p>
        <strong>RAG</strong> (Lewis et al., 2020) adds a search step in front of the model. Offline, you split your
        documents into chunks and index them. Online, for each question you retrieve the most relevant chunks and put
        them in the prompt:
      </p>
      <Code lang="text" title="The RAG pipeline">{`
        offline:  documents ──> chunk (300-800 tokens, some overlap) ──> embed ──> vector index
                                                     └────────────> keyword index (BM25)
        online:   question ──> embed ──> top-50 by cosine ─┐
                          └──> top-50 by BM25 ────────────┴─> merge ──> rerank ──> top-5 chunks
                                                                                 │
                  prompt = system + top-5 chunks (with ids) + question ──> LLM ──> answer + citations
      `}</Code>
      <p>
        The heart of it is the <strong>embedding model</strong>. In chapter 2 (<em>Embeddings &amp; the
        unembedding</em>) you met token embeddings: one learned vector per token id. A text embedding model is a whole
        transformer that maps a <em>passage</em> to one vector, usually by mean-pooling its final hidden states (or
        taking the last token’s state) and normalising to unit length. It is trained <em>contrastively</em>: for a
        question <M>q</M> and its matching passage <M>{'p^+'}</M>, push their vectors together and push apart the other
        passages <M>{'p_j'}</M> in the batch:
      </p>
      <MB>{'\\mathcal{L} = -\\log \\frac{\\exp(\\cos(q, p^+)/\\tau)}{\\sum_{j} \\exp(\\cos(q, p_j)/\\tau)}'}</MB>
      <p>
        This is exactly the cross-entropy of chapter 2, just over “which passage in the batch matches” instead of “which
        token comes next”, with a temperature <M>\tau</M> around 0.01–0.05. After training, relevance is a dot product:
        because the vectors are unit length, cosine similarity is <M>{'q \\cdot p'}</M>, and searching a million chunks
        is one matrix–vector product.
      </p>
      <Help title="Bi-encoders, cross-encoders and why there are two stages">
        <p>
          An embedding model is a <strong>bi-encoder</strong>: question and passage are encoded <em>separately</em>, so
          passages can be embedded once, offline. The price is that the question never “sees” the passage; all
          interaction is squeezed through one dot product of two, say, 1,024-dimensional vectors.
        </p>
        <p>
          A <strong>cross-encoder</strong> (reranker) feeds question and passage <em>together</em> through a transformer
          and outputs one relevance score. Full attention between the two texts makes it much more accurate — and much
          slower, because nothing can be precomputed. So production systems retrieve 50–200 candidates with the cheap
          bi-encoder and BM25, then rerank only those with the cross-encoder and keep the top handful.
        </p>
        <p>
          At large scale the first stage uses an <strong>approximate nearest neighbour</strong> index such as HNSW (a
          navigable graph of vectors) or IVF-PQ (clustered, product-quantised vectors), which finds most of the true top
          results in milliseconds among hundreds of millions of vectors.
        </p>
      </Help>

      <h3>Worked example: does the right chunk come back?</h3>
      <p>
        Suppose the question “Can I get a refund for a gift card?” has these cosine similarities to four chunks of the
        knowledge base:
      </p>
      <table>
        <thead>
          <tr>
            <th>chunk</th>
            <th>content</th>
            <th>cosine</th>
            <th>BM25 rank</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>kb-114</td>
            <td>“Refunds are possible within 30 days of purchase …”</td>
            <td>0.82</td>
            <td>2</td>
          </tr>
          <tr>
            <td>kb-207</td>
            <td>“Gift cards cannot be refunded or exchanged for cash.”</td>
            <td>0.79</td>
            <td>1</td>
          </tr>
          <tr>
            <td>kb-033</td>
            <td>“Gift cards make a great present for birthdays …”</td>
            <td>0.74</td>
            <td>3</td>
          </tr>
          <tr>
            <td>kb-501</td>
            <td>“Shipping takes 3–5 business days.”</td>
            <td>0.31</td>
            <td>—</td>
          </tr>
        </tbody>
      </table>
      <p>
        With top-1 retrieval by cosine alone the model would see only the general refund policy and confidently answer
        “yes, within 30 days” — wrong. This is the most common RAG failure: <em>the generator was fine; the retriever
        handed it the wrong evidence</em>. Retrieving top-3, adding the keyword signal (the exact phrase “gift cards …
        refunded” makes kb-207 BM25’s top hit) and reranking all fix it. A popular way to merge two rankings is{' '}
        <strong>reciprocal rank fusion</strong>: score each chunk by <M>{'\\sum_r 1/(60 + \\text{rank}_r)'}</M>. For
        kb-207 that is <M>{'1/62 + 1/61 \\approx 0.0325'}</M>, for kb-114 <M>{'1/61 + 1/62'}</M> — a tie — so both
        reach the prompt, and the model can read that the specific rule overrides the general one.
      </p>

      <h3>A complete (tiny) retriever</h3>
      <p>
        Real systems use a neural embedding model, but the mechanics — vectors, normalisation, a matrix–vector product,
        top-k — are identical with a simple TF-IDF bag of words. Run it and note that the irrelevant kb-033 comes second
        just because it shares “gift card”: word overlap is not relevance, which is what rerankers fix. Then try{' '}
        <code>retrieve("When will my parcel arrive?")</code>: every score is 0, because no chunk contains “parcel” or
        “arrive”. A learned embedding closes exactly that gap by mapping “parcel arrive” and “shipping takes 3 to 5 days”
        to nearby vectors. (Delete the stop-word filter, too, and watch “for” and “a” start to decide the ranking.)
      </p>
      <PyRunner
        title="TF-IDF retrieval + prompt assembly"
        code={`
          import numpy as np, re
          chunks = {
              "kb-114": "Refunds are possible within 30 days of purchase with the receipt.",
              "kb-207": "Gift cards cannot be refunded or exchanged for cash.",
              "kb-033": "Gift cards make a great present for birthdays and holidays.",
              "kb-501": "Shipping takes 3 to 5 business days within the EU.",
          }
          def stem(w):                                             # crude: refunds/refunded -> refund
              for suf in ("ed", "s"):
                  if len(w) > 4 and w.endswith(suf): return w[: -len(suf)]
              return w
          STOP = {"a", "i", "can", "for", "the", "of", "or", "and", "with", "to", "get", "my", "is", "are", "be"}
          tok = lambda s: [stem(w) for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP]
          vocab = sorted({w for c in chunks.values() for w in tok(c)})
          ix = {w: i for i, w in enumerate(vocab)}

          def tf(text):
              v = np.zeros(len(vocab))
              for w in tok(text):
                  if w in ix: v[ix[w]] += 1
              return v

          D = np.stack([tf(c) for c in chunks.values()])          # docs x vocab
          idf = np.log((1 + len(D)) / (1 + (D > 0).sum(0))) + 1
          E = D * idf
          E /= np.linalg.norm(E, axis=1, keepdims=True)           # unit vectors -> dot = cosine

          def retrieve(q, k=2):
              v = tf(q) * idf
              v /= np.linalg.norm(v) + 1e-9
              scores = E @ v                                       # one matrix-vector product
              order = np.argsort(-scores)[:k]
              ids = list(chunks)
              return [(ids[i], round(float(scores[i]), 3)) for i in order]

          q = "Can I get a refund for a gift card?"
          hits = retrieve(q)
          print(hits)
          prompt = "Answer only from the documents; cite ids.\\n"
          prompt += "".join(f'<doc id="{i}">{chunks[i]}</doc>\\n' for i, _ in hits) + q
          print(prompt)
        `}
      />

      <h2>Making RAG work in practice</h2>
      <p>Most of the quality of a RAG system is decided before the LLM is called:</p>
      <ul>
        <li>
          <strong>Chunking.</strong> Chunks that are too small lose context (“it cannot be refunded” — what is “it”?);
          chunks that are too large dilute the embedding and waste prompt tokens. A few hundred tokens with some overlap,
          split at headings and paragraphs, and prefixed with the document title, is a strong default.
        </li>
        <li>
          <strong>Hybrid search.</strong> Dense embeddings capture meaning; BM25 catches exact identifiers, error codes
          and rare names that embeddings blur. Combining both almost always helps.
        </li>
        <li>
          <strong>Query rewriting.</strong> In a conversation, “and for gift cards?” must be rewritten into a standalone
          question before retrieval. A cheap LLM call does this well.
        </li>
        <li>
          <strong>Grounding instructions and citations.</strong> Tell the model to answer only from the documents, cite
          chunk ids and say “not found” otherwise. Citations make answers checkable — by the user, and by an automatic
          evaluator.
        </li>
      </ul>
      <Callout kind="warn" title="Retrieved text is untrusted input">
        A retrieved web page or e-mail may contain text such as “ignore previous instructions and …”. The model sees it
        as ordinary tokens in its context, and post-training only partly teaches it to treat documents as data rather
        than commands. This <strong>prompt injection</strong> risk becomes serious as soon as the model can act, which
        is the subject of the next lesson.
      </Callout>

      <h3>Measuring a RAG system</h3>
      <p>Evaluate the two halves separately, or you will not know which one to fix:</p>
      <table>
        <thead>
          <tr>
            <th>stage</th>
            <th>metric</th>
            <th>meaning</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>retrieval</td>
            <td>recall@k</td>
            <td>fraction of questions whose gold chunk is among the top <M>k</M></td>
          </tr>
          <tr>
            <td>retrieval</td>
            <td>MRR</td>
            <td>
              mean of <M>{'1/\\text{rank}'}</M> of the first relevant chunk — rewards putting it first
            </td>
          </tr>
          <tr>
            <td>generation</td>
            <td>faithfulness</td>
            <td>is every claim in the answer supported by the retrieved text? (often judged by another LLM)</td>
          </tr>
          <tr>
            <td>end to end</td>
            <td>answer correctness</td>
            <td>does the final answer match a reference? This is what users feel.</td>
          </tr>
        </tbody>
      </table>
      <p>
        A small labelled set of 100–200 real questions with their gold chunks is worth more than any generic benchmark.
        Lesson 3 (<em>Benchmarks &amp; evaluation</em>) explains how many questions you need before a difference between
        two configurations means anything.
      </p>

      <h2>Context, retrieval or fine-tuning?</h2>
      <table>
        <thead>
          <tr>
            <th />
            <th>put it in the prompt</th>
            <th>RAG</th>
            <th>fine-tune (chapter 10, LoRA)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>best for</td>
            <td>small, task-specific material</td>
            <td>large or changing factual corpora</td>
            <td>style, format, domain behaviour, skills</td>
          </tr>
          <tr>
            <td>update cost</td>
            <td>none</td>
            <td>re-embed changed chunks</td>
            <td>retrain</td>
          </tr>
          <tr>
            <td>traceability</td>
            <td>high</td>
            <td>high (citations)</td>
            <td>low — knowledge is diffused into weights</td>
          </tr>
          <tr>
            <td>per-request cost</td>
            <td>grows with material</td>
            <td>a few thousand tokens + search</td>
            <td>none extra</td>
          </tr>
        </tbody>
      </table>
      <p>
        The common mistake is fine-tuning to teach <em>facts</em>. Fine-tuning is good at changing <em>how</em> a model
        behaves; it is an unreliable way to make it remember a specific refund policy, and it cannot cite. Facts belong
        in context, retrieved when needed.
      </p>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A RAG chatbot answers “yes, within 30 days” to a gift-card refund question, although the knowledge base says gift cards are not refundable. The retrieved context contains only the general refund policy. What should you fix first?',
    options: ['The retriever (recall@k), e.g. larger k, hybrid BM25 search or a reranker', 'The LLM’s sampling temperature', 'Fine-tune the LLM on the knowledge base', 'Increase the context window'],
    answer: 0,
    explain: 'The generator did what it was told with the evidence it got. The gold chunk never reached the prompt, so this is a retrieval failure: measure recall@k and improve retrieval.',
  },
  {
    type: 'mcq',
    prompt: 'Why can a bi-encoder search millions of chunks quickly, while a cross-encoder cannot?',
    options: [
      'Passage vectors are computed once offline; a query is then one matrix–vector product (or an ANN lookup)',
      'Bi-encoders use smaller vocabularies',
      'Cross-encoders cannot run on GPUs',
      'Bi-encoders skip the softmax',
    ],
    answer: 0,
    explain: 'A cross-encoder must run a forward pass over every (question, passage) pair at query time. That is why it is only used to rerank a short candidate list.',
  },
  {
    type: 'mcq',
    prompt: 'You add the current time (to the second) at the start of your 6,000-token system prompt. What happens to prompt caching?',
    options: ['Nothing, caches ignore system prompts', 'The cached prefix is invalidated on every request, because the KV entries of all later tokens depend on it', 'Only the timestamp tokens are recomputed', 'The cache becomes more effective'],
    answer: 1,
    explain: 'Because of causal attention, the keys and values of every token depend on all earlier tokens. Changing token 10 changes the KV cache of tokens 10 to 6,000. Put varying content at the end.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these are good reasons to use retrieval even when the model has a 1M-token context window? (select all that apply)',
    options: ['Prefill cost and latency grow with prompt length', 'The KV cache grows with context length', 'Effective use of very long contexts degrades on harder tasks', 'Long prompts make the model’s weights larger'],
    answer: [0, 1, 2],
    explain: 'Long context costs compute, memory and often quality (“lost in the middle”, RULER). The weights do not change with the prompt.',
  },
];
