import type { Question } from '../../types';
import { Code } from '../../../components/ui/Code';
import { Help } from '../../../components/ui/Help';
import { M, MB } from '../../../components/ui/Math';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { PostTrainingTemplateWidget } from '../../../widgets/llm/PostTrainingTemplate';

export default function Lesson() {
  return (
    <>
      <p>
        A freshly pretrained model is a <strong>document completer</strong>. It has read trillions of tokens and is
        superb at one thing: continuing whatever text it is given in the most plausible way. Ask it “What is the capital
        of France?” and a perfectly good continuation — for a web page — is another quiz question: “What is the capital
        of Germany? What is the capital of Italy?” Nothing in next-token prediction says <em>answer the question</em>.
        Post-training is everything that turns this raw predictor into the assistant you chat with. This lesson covers
        its first and simplest stage: <strong>supervised fine-tuning (SFT)</strong> on example conversations, and the{' '}
        <strong>chat template</strong> that gives those conversations a machine-readable shape.
      </p>

      <h2>From base model to assistant</h2>
      <p>
        The base model already “knows” almost everything the assistant will know — facts, grammar, code, the style of a
        helpful answer (the internet contains plenty of those). What it lacks is a <em>default behaviour</em>: which of
        the many personas in its training data should it play? Post-training selects and sharpens one of them.
      </p>
      <table>
        <thead>
          <tr>
            <th>stage</th>
            <th>data</th>
            <th>signal</th>
            <th>typical size</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Pretraining</td>
            <td>web, books, code</td>
            <td>next token on raw text</td>
            <td>10–40 trillion tokens</td>
          </tr>
          <tr>
            <td>Mid-training (optional)</td>
            <td>high-quality, long-context, reasoning-heavy text</td>
            <td>next token, annealed learning rate</td>
            <td>~0.1–1 trillion tokens</td>
          </tr>
          <tr>
            <td>
              <strong>SFT</strong> (this lesson)
            </td>
            <td>prompt → ideal response conversations</td>
            <td>next token, on the responses only</td>
            <td>10<sup>4</sup>–10<sup>6</sup> conversations (~10<sup>8</sup>–10<sup>10</sup> tokens)</td>
          </tr>
          <tr>
            <td>Preference tuning (lesson 2)</td>
            <td>pairs of answers, one preferred</td>
            <td>“A is better than B”</td>
            <td>10<sup>4</sup>–10<sup>6</sup> pairs</td>
          </tr>
          <tr>
            <td>RL with verifiable rewards (lesson 3)</td>
            <td>problems with checkable answers</td>
            <td>reward from a checker</td>
            <td>10<sup>4</sup>–10<sup>5</sup> problems, many samples each</td>
          </tr>
        </tbody>
      </table>
      <p>
        The asymmetry is striking. A 15-trillion-token pretraining run versus, say, 2 billion tokens of SFT: post-training
        sees about <M>{'2 \\times 10^9 / 1.5 \\times 10^{13} \\approx 0.013\\%'}</M> as much data. Yet it changes how the
        model behaves more than anything else. The landmark demonstration was OpenAI’s InstructGPT (2022): human raters
        preferred answers from a 1.3-billion-parameter post-trained model over those of the 175-billion-parameter base
        GPT-3 — a model 100× bigger. (Reinforcement learning on reasoning has since grown post-training compute
        considerably; lesson 3 returns to that.)
      </p>
      <Callout kind="tip" title="The superficial alignment hypothesis">
        Meta’s LIMA paper (2023) fine-tuned a 65B base model on only <strong>1,000</strong> carefully curated
        conversations and got an assistant competitive with much more heavily tuned models of the time. Its conclusion:
        almost all knowledge and capability comes from pretraining; SFT mainly teaches the <em>format and style</em> of
        interaction. It is an overstatement for skills like multi-step reasoning or tool use, but a useful first
        approximation — and the reason data <em>quality</em> matters far more than quantity in SFT.
      </Callout>

      <h2>Chat templates: giving a conversation a shape</h2>
      <p>
        A transformer consumes one flat sequence of token ids. A conversation, however, has structure: an optional{' '}
        <strong>system</strong> message (instructions from the developer), alternating <strong>user</strong> and{' '}
        <strong>assistant</strong> turns, and in modern models <strong>tool</strong> calls and results and hidden{' '}
        <strong>reasoning</strong>. A chat template serialises that structure into text with{' '}
        <strong>special tokens</strong> marking where each turn starts and ends.
        <Help title="Why special tokens have to be special">
          <p>
            Tokens like <code>{'<|im_start|>'}</code> or <code>{'<|eot_id|>'}</code> are added to the vocabulary as{' '}
            <em>single ids</em> (chapter 2). The tokenizer is configured so that when a user types the literal string
            “&lt;|im_start|&gt;” in a message, it is split into ordinary pieces (<code>&lt;</code>, <code>|</code>,{' '}
            <code>im</code>, …) rather than mapped to the special id.
          </p>
          <p>
            This is a security boundary: if user text could produce real role markers, a user (or a malicious web page
            pulled in by a RAG system) could forge a fake “system” turn. It does not make prompt injection impossible —
            the model can still be <em>persuaded</em> by ordinary text — but it removes the cheapest attack.
          </p>
          <p>
            Their embeddings start out random (or as an average of other embeddings) and are learned entirely during
            post-training, which is one reason a base model does not understand its own chat template.
          </p>
        </Help>
      </p>
      <p>The same two-turn exchange in the two most common families:</p>
      <Code lang="text" title="ChatML (Qwen, many open models)">{`
        <|im_start|>system
        You are a concise maths tutor.<|im_end|>
        <|im_start|>user
        What is 2 + 3?<|im_end|>
        <|im_start|>assistant
        2 + 3 = 5.<|im_end|>
      `}</Code>
      <Code lang="text" title="Llama 3">{`
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>

        You are a concise maths tutor.<|eot_id|><|start_header_id|>user<|end_header_id|>

        What is 2 + 3?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

        2 + 3 = 5.<|eot_id|>
      `}</Code>
      <p>
        At inference time the server renders the conversation so far and then appends the <em>assistant header</em>{' '}
        without any content — <code>{'<|im_start|>assistant\\n'}</code>. That is the “generation prompt”: the most
        plausible continuation of a document that ends there is an assistant reply. The model then writes its answer and
        finishes by emitting the end-of-turn token, which the server treats as the stop signal (chapter 6). Everything
        an assistant does is still next-token prediction; the template merely sets up a document in which the next
        tokens <em>are</em> the answer.
      </p>
      <Code lang="python" title="Rendering a template with Hugging Face transformers">{`
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        messages = [
            {"role": "system", "content": "You are a concise maths tutor."},
            {"role": "user", "content": "What is 2 + 3?"},
        ]
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)   # ends with "<|im_start|>assistant\\n"
        ids = tok(text, add_special_tokens=False).input_ids          # the template already has its specials
      `}</Code>
      <p>
        The template itself ships with the model (a small Jinja program in <code>tokenizer_config.json</code> or the GGUF
        metadata). Templates also encode role rules — Gemma, for instance, has no system role and folds the system text
        into the first user turn — and the formats for tools and reasoning, covered in chapter 11 and lesson 3.
      </p>
      <Callout kind="warn" title="The #1 cause of a “dumb” local model">
        Using the wrong template, or applying it twice (a doubled <code>{'<|begin_of_text|>'}</code>, a missing
        generation prompt, the wrong end-of-turn token as the stop string) silently degrades a model: it was only ever
        trained on one exact layout. Symptoms include answers that never stop, the model writing the user’s next turn
        for them, or noticeably worse quality. When a downloaded model misbehaves, check the template first.
      </Callout>

      <PostTrainingTemplateWidget />

      <h2>The SFT objective: next-token loss with a mask</h2>
      <p>
        SFT is ordinary language-model training (chapter 2) on rendered conversations, with one change: the
        cross-entropy is computed <strong>only on the assistant’s tokens</strong>. For a conversation rendered as tokens{' '}
        <M>{'t_1, \\dots, t_n'}</M> and a mask <M>{'m_i \\in \\{0, 1\\}'}</M> that is 1 on assistant tokens:
      </p>
      <MB>{'\\mathcal{L}_{\\text{SFT}} = -\\frac{1}{\\sum_i m_i} \\sum_{i} m_i \\log p_\\theta(t_i \\mid t_{<i})'}</MB>
      <p>
        The prompt tokens are still fed through the model — the answer depends on them — they just are not{' '}
        <em>targets</em>. In PyTorch you implement the mask by setting those labels to <code>-100</code>, the{' '}
        <code>ignore_index</code> of <code>F.cross_entropy</code>:
      </p>
      <Code lang="python" title="Building labels for one conversation">{`
        import torch, torch.nn.functional as F

        def build_example(segments):
            """segments: list of (token_ids, trainable) in document order."""
            ids, labels = [], []
            for toks, trainable in segments:
                ids += toks
                labels += toks if trainable else [-100] * len(toks)
            return torch.tensor(ids), torch.tensor(labels)

        # system+user turns and the assistant header: not trainable
        # assistant content + its <|im_end|>: trainable
        ids, labels = build_example([(prompt_ids, False), (answer_ids + [IM_END], True)])

        logits = model(ids[None])[0]                      # (n, vocab)
        loss = F.cross_entropy(logits[:-1], labels[1:],   # shift: position i predicts token i+1
                               ignore_index=-100)
      `}</Code>
      <p>
        <strong>Why mask the prompt?</strong> Three reasons. First, capacity: we want the gradient spent on producing
        good answers, not on modelling what users type. Second, behaviour: a model trained on user turns learns to{' '}
        <em>write</em> user turns, and is more prone to continuing the conversation on the user’s behalf. Third, many
        prompts are synthetic, repetitive or deliberately adversarial (jailbreak attempts paired with refusals) — text we
        do not want the model to imitate. The ablations are mixed on raw benchmark impact, but assistant-only loss is
        the default in essentially every SFT library.
      </p>
      <p>
        <strong>Why train the end-of-turn token?</strong> Knowing when to stop is a behaviour too. If{' '}
        <code>{'<|im_end|>'}</code> were masked, the model would never learn to emit it and generation would run until{' '}
        <code>max_tokens</code>.
      </p>

      <h3>A worked example</h3>
      <p>
        A conversation with a 120-token system prompt, a 30-token user turn and a 250-token answer, plus template
        overhead (say 4 tokens per turn header and one end-of-turn token per turn):
      </p>
      <table>
        <thead>
          <tr>
            <th>segment</th>
            <th>tokens</th>
            <th>in the loss?</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>system header + text + end</td>
            <td>4 + 120 + 1 = 125</td>
            <td>no</td>
          </tr>
          <tr>
            <td>user header + text + end</td>
            <td>4 + 30 + 1 = 35</td>
            <td>no</td>
          </tr>
          <tr>
            <td>assistant header</td>
            <td>4</td>
            <td>no (the server writes it)</td>
          </tr>
          <tr>
            <td>assistant text + end-of-turn</td>
            <td>250 + 1 = 251</td>
            <td>
              <strong>yes</strong>
            </td>
          </tr>
          <tr>
            <td>
              <strong>total</strong>
            </td>
            <td>415</td>
            <td>251 / 415 ≈ 60%</td>
          </tr>
        </tbody>
      </table>
      <p>
        The model runs a forward pass over all 415 tokens but receives gradient from 251 of them. The loss is averaged
        over those 251, so a reply that is “2 + 3 = 5.” and a reply of 2,000 tokens count very differently in a batch.
        <Help title="Averaging over tokens or over conversations?">
          <p>
            If the loss is averaged over all trainable tokens in a batch, long answers dominate: a 2,000-token answer
            contributes 200× the gradient of a 10-token one. If it is first averaged per conversation and then across
            conversations, every example counts equally, and short answers get relatively more weight per token.
          </p>
          <p>
            Neither is “correct”; the choice subtly shifts the model towards longer or shorter replies. Libraries differ
            in their default, which is one reason the same data can give different models in different frameworks. The
            same question reappears in lesson 3 for GRPO, where it affects how response length evolves during RL.
          </p>
        </Help>
      </p>
      <PyRunner
        title="Masked vs unmasked loss on a toy conversation"
        code={`
          import numpy as np
          rng = np.random.default_rng(0)

          # Per-token log-probabilities a model assigns to one rendered conversation.
          # Prompt tokens are hard to predict (users are unpredictable), answer tokens easier.
          prompt_lp = rng.normal(-3.0, 1.0, size=164)    # system + user + assistant header
          answer_lp = rng.normal(-0.8, 0.4, size=251)    # assistant reply + end-of-turn
          logp = np.concatenate([prompt_lp, answer_lp])
          mask = np.concatenate([np.zeros(164), np.ones(251)])

          full_loss   = -logp.mean()
          masked_loss = -(logp * mask).sum() / mask.sum()
          print(f"trainable fraction : {mask.mean():.0%}")
          print(f"loss on all tokens : {full_loss:.3f} nats")
          print(f"loss on answer only: {masked_loss:.3f} nats   <- what SFT optimises")
          print(f"answer perplexity  : {np.exp(masked_loss):.2f}")
        `}
      />

      <h3>Packing</h3>
      <p>
        Conversations vary from 50 to 50,000 tokens. Padding each batch to the longest one wastes most of the compute,
        so trainers <strong>pack</strong> several conversations into one fixed-length sequence (say 8,192 tokens). To
        stop a conversation attending to the one packed before it, the attention mask is made{' '}
        <em>block-diagonal</em> (each document only sees itself), and positions restart at 0 for each document. Without
        the block mask, packing still works surprisingly well, but it leaks context across unrelated examples.
      </p>

      <h2>How SFT is run</h2>
      <p>
        Mechanically, SFT is a short continuation of pretraining with the same optimizer (AdamW, chapter 1), but with
        settings chosen to change behaviour without erasing knowledge:
      </p>
      <table>
        <thead>
          <tr>
            <th>knob</th>
            <th>pretraining</th>
            <th>full-parameter SFT</th>
            <th>why</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>peak learning rate</td>
            <td>~1e-4 – 3e-4 (large models lower)</td>
            <td>~5e-6 – 2e-5</td>
            <td>small steps preserve pretrained knowledge</td>
          </tr>
          <tr>
            <td>epochs</td>
            <td>≈ 1 (each token seen once)</td>
            <td>1–3</td>
            <td>more epochs overfit and make outputs formulaic</td>
          </tr>
          <tr>
            <td>tokens</td>
            <td>10<sup>13</sup></td>
            <td>10<sup>8</sup> – 10<sup>10</sup></td>
            <td>behaviour is cheap to teach, knowledge is not</td>
          </tr>
          <tr>
            <td>sequence content</td>
            <td>raw documents</td>
            <td>rendered conversations, prompt masked</td>
            <td>train only the behaviour we want</td>
          </tr>
        </tbody>
      </table>
      <p>
        The main danger is <strong>catastrophic forgetting</strong>: fine-tuning hard on a narrow distribution (say,
        only customer-support chats) degrades skills the SFT data never exercises, such as coding or other languages.
        The remedies are a low learning rate, a <em>diverse</em> mixture (maths, code, multilingual, safety, long
        context, tool use, plain chit-chat), and sometimes mixing a little pretraining data back in. If you only want to
        adapt a model cheaply, parameter-efficient methods such as LoRA (chapter 10) train a tiny set of extra weights
        and forget less, partly because they <em>can</em> change less.
      </p>

      <h2>Where SFT data comes from</h2>
      <ul>
        <li>
          <strong>Human-written demonstrations.</strong> InstructGPT’s SFT set was about 13,000 prompts with answers
          written by contractors. High quality, but slow and expensive: a careful expert answer to a hard question can
          take an hour.
        </li>
        <li>
          <strong>Synthetic data from a stronger model (distillation).</strong> Today most SFT tokens are generated by
          other LLMs: a teacher model answers a large pool of prompts, and filters (reward models, LLM judges,
          execution of code, answer checking) keep the good ones. Open recipes such as AllenAI’s Tülu 3 use SFT mixes of
          roughly a million examples built largely this way. Distilling a big reasoning model’s outputs into a small
          model is the cheapest way to make the small model reason (lesson 3).
        </li>
        <li>
          <strong>Rejection sampling from the model itself.</strong> Sample several answers from the current model,
          keep the best according to a reward model or checker, and fine-tune on them. Llama 2 and 3 iterated this over
          several rounds; it blurs the line between SFT and reinforcement learning.
        </li>
        <li>
          <strong>Targeted sets.</strong> Safety (harmful requests paired with refusals, and — just as important —
          borderline-but-fine requests paired with helpful answers so the model does not over-refuse), formatting,
          tool-calling traces, multi-turn coherence, long-context retrieval.
        </li>
      </ul>
      <Callout kind="info" title="Persona, honesty and “I don’t know”">
        SFT is also where the model learns <em>who it is</em>: its name, its tone, that it is an AI, how to decline.
        These are just more examples in the mix. Notice a subtle trap: if SFT data contains confident answers about facts
        the base model does not actually know, the model learns that the expected behaviour is to produce a confident
        answer <em>regardless</em> of knowing — a recipe for hallucination. Studies (e.g. Gekhman et al., 2024) found
        that fine-tuning on examples introducing new knowledge is learned slowly and increases hallucination. Good SFT
        data teaches the model to answer what it knows and say “I’m not sure” about what it does not.
      </Callout>

      <h2>What imitation cannot do</h2>
      <p>SFT is behaviour cloning — learning by copying — and copying has limits:</p>
      <ol>
        <li>
          <strong>The ceiling is the demonstrator.</strong> A model trained to imitate answers is, at best, as good as
          the answers. Writing an excellent answer is much harder than <em>recognising</em> one: most people cannot write
          a great poem but can tell which of two poems is better.
        </li>
        <li>
          <strong>No negative signal.</strong> SFT only says “make this more likely”. It never says “this particular
          kind of answer is bad”, so the model learns little about which mistakes to avoid.
        </li>
        <li>
          <strong>Exposure bias.</strong> During training the model always continues a perfect prefix (teacher
          forcing). At inference it continues its own, imperfect output, and errors can compound in ways it never saw.
        </li>
        <li>
          <strong>One right answer.</strong> For “write a haiku about autumn” there are millions of good responses; the
          SFT loss pulls the model towards one specific one per example.
        </li>
      </ol>
      <p>
        All four are fixed by moving from “copy this” to “this is better than that” and, eventually, “here is how well
        you did”: preference tuning (lesson 2) and reinforcement learning (lesson 3). The SFT model is their starting
        point — usually called the <strong>reference policy</strong>, because later stages measure how far they have
        drifted from it.
      </p>

      <h2>Summary</h2>
      <ul>
        <li>A base model completes documents; post-training picks the assistant persona out of everything it can imitate.</li>
        <li>
          Chat templates serialise roles with special single-token markers; the server appends the assistant header
          (generation prompt) and stops on the end-of-turn token. A wrong template silently breaks a model.
        </li>
        <li>
          SFT is next-token cross-entropy on rendered conversations, with the loss masked to assistant tokens (labels{' '}
          <code>-100</code>) but including each reply’s end-of-turn token.
        </li>
        <li>
          It uses tiny amounts of data relative to pretraining, a low learning rate and 1–3 epochs; quality and diversity
          matter more than quantity, and most data today is synthetic and filtered.
        </li>
        <li>Imitation is capped by the demonstrator and has no negative signal — the motivation for preference tuning and RL.</li>
      </ul>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'You send “What is the capital of France?” to a **base** model with no template. Which continuation is most typical?',
    options: [
      'More quiz-style questions, e.g. “What is the capital of Germany?”',
      'A polite refusal',
      '“Paris.” followed by the end-of-turn token',
      'An error, because base models cannot take questions',
    ],
    answer: 0,
    explain: 'A base model continues documents. Lists of quiz questions are a common document shape on the web, so continuing the list is plausible. Answering-then-stopping is a behaviour taught by SFT and the chat template.',
  },
  {
    type: 'mcq',
    prompt: 'In assistant-only SFT, which tokens of `<|im_start|>assistant\\n2 + 3 = 5.<|im_end|>` receive a loss?',
    options: [
      '`2 + 3 = 5.` and `<|im_end|>`',
      'Only `2 + 3 = 5.`',
      'All of them, including `<|im_start|>assistant\\n`',
      'Only `<|im_end|>`',
    ],
    answer: 0,
    explain: 'The header is part of the prompt — at inference time the server writes it as the generation prompt. The content and the end-of-turn token are trained, so the model learns what to say and when to stop.',
  },
  {
    type: 'mcq',
    prompt: 'A conversation has 300 prompt tokens and 100 answer tokens. SFT averages the loss over trained tokens. How many positions does the forward pass process, and how many contribute to the loss?',
    options: ['400 processed, 100 in the loss', '100 processed, 100 in the loss', '400 processed, 400 in the loss', '300 processed, 100 in the loss'],
    answer: 0,
    explain: 'The model must read the prompt to produce the answer, so all 400 tokens go through the forward pass. Masked positions just have label `-100` and contribute neither loss nor direct gradient targets.',
  },
  {
    type: 'mcq',
    prompt: 'A downloaded chat model keeps writing “User: …” turns for you after answering. What is the most likely cause?',
    options: [
      'The prompt is not rendered with the model’s chat template, or its end-of-turn token is not used as the stop token',
      'The temperature is too low',
      'The model has too few parameters',
      'The KV cache is too small',
    ],
    answer: 0,
    explain: 'The model was trained to end a reply with one specific end-of-turn token. With the wrong template it never sees the layout it was trained on, or the server does not stop on that token, so it continues the document by inventing the next turn.',
  },
  {
    type: 'mcq',
    prompt: 'Select **all** limitations of SFT that motivate preference tuning and RL.',
    options: [
      'The model can at best match the quality of its demonstrations',
      'It provides no signal about which answers are bad',
      'It cannot change the model’s output format',
      'It trains on perfect prefixes, not on the model’s own outputs',
    ],
    answer: [0, 1, 3],
    explain: 'SFT is behaviour cloning: capped by the demonstrator, positive-only, and trained with teacher forcing (exposure bias). Changing format is exactly what SFT is best at.',
  },
];
