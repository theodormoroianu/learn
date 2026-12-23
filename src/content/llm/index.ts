import type { TrackMeta } from '../types';

export const llmTrack: TrackMeta = {
  id: 'llm',
  title: 'LLMs & Transformers',
  tagline: 'From a single neuron to mixture-of-experts — understand how modern language models really work.',
  description:
    'Build up from neural-network basics, tokens and embeddings to attention and the full transformer, then learn how frontier models are trained, served, made efficient (KV-cache tricks, sparse & linear attention, MoE), post-trained into reasoning assistants, quantized to run at home, and evaluated — ending with a line-by-line reading of a real 2026 architecture write-up.',
  chapters: [
    {
      id: 'foundations',
      title: 'Neural-network foundations',
      summary: 'Vectors, neurons, gradients and optimizers — the minimum deep learning you need.',
      lessons: [
        { id: 'vectors', title: 'Vectors, matrices & softmax', summary: 'Dot products, matrix multiplication and turning scores into probabilities.', minutes: 14, requires: ['python/foundations/numpy'], load: () => import('./c1/l1') },
        { id: 'neural-nets', title: 'Neurons, layers & activations', summary: 'Linear layers, non-linearities and why stacking them makes a universal function approximator.', minutes: 15, requires: ['foundations/vectors'], load: () => import('./c1/l2') },
        { id: 'backprop', title: 'Loss, gradients & backpropagation', summary: 'How a loss function and the chain rule tell every weight which way to move.', minutes: 18, requires: ['foundations/neural-nets', 'stats/probability/random-variables'], load: () => import('./c1/l3') },
        { id: 'optimizers', title: 'Optimizers & training dynamics', summary: 'SGD, momentum, Adam/AdamW, learning-rate schedules and what a healthy loss curve looks like.', minutes: 15, requires: ['foundations/backprop'], load: () => import('./c1/l4') },
      ],
      loadQuiz: () => import('./c1/quiz'),
    },
    {
      id: 'language-modeling',
      title: 'Text as numbers',
      summary: 'Turning text into tokens and vectors, and the next-token prediction objective.',
      lessons: [
        { id: 'tokenization', title: 'Tokenization & BPE', summary: 'How byte-pair encoding splits text into a fixed vocabulary of sub-word tokens.', minutes: 15, requires: ['foundations/vectors'], load: () => import('./c2/l1') },
        { id: 'embeddings', title: 'Embeddings & the unembedding', summary: 'Mapping token ids to learned vectors and back to scores over the vocabulary.', minutes: 14, requires: ['language-modeling/tokenization', 'foundations/neural-nets'], load: () => import('./c2/l2') },
        { id: 'next-token', title: 'Next-token prediction, cross-entropy & perplexity', summary: 'The single training objective behind every LLM and how to measure it.', minutes: 16, requires: ['language-modeling/embeddings', 'foundations/backprop'], load: () => import('./c2/l3') },
      ],
      loadQuiz: () => import('./c2/quiz'),
    },
    {
      id: 'attention',
      title: 'Attention',
      summary: 'The one idea that powers every modern LLM, built from scratch.',
      lessons: [
        { id: 'why-attention', title: 'From RNNs to attention', summary: 'Why recurrent networks struggle with long context and how attention fixes it.', minutes: 13, requires: ['language-modeling/next-token'], load: () => import('./c3/l1') },
        { id: 'qkv', title: 'Queries, keys & values', summary: 'Scaled dot-product attention as a soft, differentiable dictionary lookup.', minutes: 18, requires: ['attention/why-attention'], load: () => import('./c3/l2') },
        { id: 'multi-head', title: 'Multi-head causal self-attention', summary: 'Causal masking and running several attention heads in parallel.', minutes: 17, requires: ['attention/qkv'], load: () => import('./c3/l3') },
      ],
      loadQuiz: () => import('./c3/quiz'),
    },
    {
      id: 'transformer',
      title: 'The Transformer',
      summary: 'Residual streams, normalisation, feed-forward layers, positions — and a complete GPT forward pass.',
      lessons: [
        { id: 'block', title: 'The transformer block & residual stream', summary: 'Pre-norm blocks, RMSNorm, gated feed-forward layers and the residual stream.', minutes: 17, requires: ['attention/multi-head'], load: () => import('./c4/l1') },
        { id: 'positions', title: 'Positional information: sinusoids to RoPE', summary: 'How a permutation-invariant layer learns word order, from sinusoids to rotary embeddings.', minutes: 16, requires: ['transformer/block'], load: () => import('./c4/l2') },
        { id: 'gpt', title: 'The full decoder-only model', summary: 'Putting it all together: a complete GPT forward pass and where the parameters live.', minutes: 20, requires: ['transformer/positions'], load: () => import('./c4/l3') },
      ],
      loadQuiz: () => import('./c4/quiz'),
    },
    {
      id: 'pretraining',
      title: 'Training at scale',
      summary: 'Data, scaling laws, number formats and how training is spread across thousands of GPUs.',
      lessons: [
        { id: 'data', title: 'Pretraining data', summary: 'Where trillions of training tokens come from and how they are filtered, deduplicated and mixed.', minutes: 13, requires: ['transformer/gpt'], load: () => import('./c5/l1') },
        { id: 'scaling-laws', title: 'Scaling laws & compute budgets', summary: 'How loss falls with parameters, data and compute, and how to split a fixed budget.', minutes: 16, requires: ['pretraining/data', 'foundations/optimizers'], load: () => import('./c5/l2') },
        { id: 'distributed', title: 'Mixed precision & distributed training', summary: 'Floating-point formats and data, tensor and pipeline parallelism across many GPUs.', minutes: 18, requires: ['pretraining/scaling-laws'], load: () => import('./c5/l3') },
      ],
      loadQuiz: () => import('./c5/quiz'),
    },
    {
      id: 'inference',
      title: 'Inference',
      summary: 'How text is generated, why the KV cache dominates, and how serving gets fast.',
      lessons: [
        { id: 'decoding', title: 'Decoding & sampling', summary: 'Greedy decoding, temperature, top-k and top-p sampling.', minutes: 14, requires: ['transformer/gpt'], load: () => import('./c6/l1') },
        { id: 'kv-cache', title: 'The KV cache, prefill & decode', summary: 'Why generation caches keys and values, and why decoding is memory-bandwidth bound.', minutes: 18, requires: ['inference/decoding'], load: () => import('./c6/l2') },
        { id: 'serving', title: 'Speculative decoding, MTP & serving', summary: 'Draft models, multi-token prediction, batching and paged KV memory in production servers.', minutes: 16, requires: ['inference/kv-cache'], load: () => import('./c6/l3') },
      ],
      loadQuiz: () => import('./c6/quiz'),
    },
    {
      id: 'efficient-attention',
      title: 'Efficient attention & long context',
      summary: 'MQA/GQA/MLA, sparse and flash attention, linear attention and hybrid models.',
      lessons: [
        { id: 'mqa-gqa-mla', title: 'Shrinking the KV cache: MQA, GQA & MLA', summary: 'Sharing or compressing keys and values to cut KV-cache memory.', minutes: 16, requires: ['inference/kv-cache'], load: () => import('./c7/l1') },
        { id: 'sparse-flash', title: 'Sliding windows, sparse attention & FlashAttention', summary: 'Attending to fewer tokens, and computing exact attention without materialising the score matrix.', minutes: 18, requires: ['efficient-attention/mqa-gqa-mla'], load: () => import('./c7/l2') },
        { id: 'linear-attention', title: 'Linear attention, SSMs & DeltaNet', summary: 'Replacing the growing KV cache with a fixed-size recurrent state.', minutes: 20, requires: ['efficient-attention/sparse-flash'], load: () => import('./c7/l3') },
        { id: 'hybrids', title: 'Hybrid architectures & long context', summary: 'Mixing full and linear attention layers, and extending the context window.', minutes: 15, requires: ['efficient-attention/linear-attention'], load: () => import('./c7/l4') },
      ],
      loadQuiz: () => import('./c7/quiz'),
    },
    {
      id: 'moe',
      title: 'Mixture of Experts',
      summary: 'Sparse expert layers: routing, load balancing and the designs of 2025–2026 models.',
      lessons: [
        { id: 'routing', title: 'Experts, routers & active parameters', summary: 'Top-k routing to expert feed-forward layers, and total versus active parameters.', minutes: 15, requires: ['transformer/gpt'], load: () => import('./c8/l1') },
        { id: 'balancing', title: 'Load balancing & expert parallelism', summary: 'Keeping experts evenly used and spreading them across devices.', minutes: 15, requires: ['moe/routing', 'pretraining/distributed'], load: () => import('./c8/l2') },
        { id: 'modern-moe', title: 'Modern MoE designs', summary: 'Fine-grained and shared experts and the design choices of recent open models.', minutes: 16, requires: ['moe/balancing'], load: () => import('./c8/l3') },
      ],
      loadQuiz: () => import('./c8/quiz'),
    },
    {
      id: 'post-training',
      title: 'Post-training',
      summary: 'From a raw text predictor to a helpful, reasoning assistant: SFT, RLHF, DPO and RLVR.',
      lessons: [
        { id: 'sft', title: 'Instruction tuning & chat templates', summary: 'Supervised fine-tuning on conversations and the special tokens that structure a chat.', minutes: 14, requires: ['pretraining/scaling-laws'], load: () => import('./c9/l1') },
        { id: 'preference', title: 'Preference tuning: RLHF & DPO', summary: 'Teaching a model which answers people prefer, with reward models or directly.', minutes: 17, requires: ['post-training/sft'], load: () => import('./c9/l2') },
        { id: 'reasoning', title: 'Reasoning models, RLVR & test-time compute', summary: 'Reinforcement learning with verifiable rewards and trading inference compute for accuracy.', minutes: 17, requires: ['post-training/preference', 'inference/decoding'], load: () => import('./c9/l3') },
      ],
      loadQuiz: () => import('./c9/quiz'),
    },
    {
      id: 'local',
      title: 'Running models yourself',
      summary: 'Quantization, memory and bandwidth math, local inference and LoRA fine-tuning.',
      lessons: [
        { id: 'quantization', title: 'Quantization: from BF16 to MXFP4', summary: 'Storing weights in fewer bits with block scales, and what it costs in quality.', minutes: 17, requires: ['pretraining/distributed'], load: () => import('./c10/l1') },
        { id: 'hardware', title: 'Hardware & memory math', summary: 'Estimating memory footprint and tokens per second from model size and bandwidth.', minutes: 16, requires: ['local/quantization', 'inference/kv-cache'], load: () => import('./c10/l2') },
        { id: 'lora', title: 'Fine-tuning on a budget: LoRA & QLoRA', summary: 'Training small low-rank adapters on top of a frozen, possibly quantized model.', minutes: 14, requires: ['local/quantization', 'post-training/sft'], load: () => import('./c10/l3') },
      ],
      loadQuiz: () => import('./c10/quiz'),
    },
    {
      id: 'applications',
      title: 'Using & evaluating LLMs',
      summary: 'RAG, agents, benchmarks — and a capstone reading of a real architecture write-up.',
      lessons: [
        { id: 'rag', title: 'Prompting, context & RAG', summary: 'Getting the right information into the context window with prompts and retrieval.', minutes: 15, requires: ['language-modeling/embeddings', 'post-training/sft'], load: () => import('./c11/l1') },
        { id: 'agents', title: 'Tool use & agents', summary: 'Function calling and the loop that turns a model into an agent.', minutes: 15, requires: ['applications/rag'], load: () => import('./c11/l2') },
        { id: 'evaluation', title: 'Benchmarks & evaluation', summary: 'What popular benchmarks measure, contamination, and how to evaluate a model yourself.', minutes: 15, requires: ['post-training/reasoning'], load: () => import('./c11/l3') },
        { id: 'capstone', title: 'Capstone: reading the Mistral 5 architecture notes', summary: 'A line-by-line reading of a real 2026 architecture write-up using everything from the track.', minutes: 22, requires: ['efficient-attention/hybrids', 'moe/modern-moe', 'local/hardware', 'applications/evaluation'], load: () => import('./c11/l4') },
      ],
      loadQuiz: () => import('./c11/quiz'),
    },
    {
      id: 'beyond',
      title: 'Inside & beyond the text model',
      summary: 'Looking inside a trained network, transformers that see and hear, and distilling big models into small ones.',
      lessons: [
        { id: 'interpretability', title: 'Interpretability: what is going on inside', summary: 'Probes, the logit lens, circuits, superposition, sparse autoencoders and steering.', minutes: 18, requires: ['transformer/gpt', 'post-training/preference'], load: () => import('./c12/l1') },
        { id: 'multimodal', title: 'Multimodal models: images, audio & video', summary: 'Vision transformers, patch and audio tokens, CLIP, vision-language models and image generation.', minutes: 17, requires: ['transformer/gpt', 'applications/rag'], load: () => import('./c12/l2') },
        { id: 'distillation', title: 'Distillation & small models', summary: 'Teaching a small student from a big teacher: soft targets, on-policy distillation, pruning and why small models got so good.', minutes: 15, requires: ['post-training/reasoning', 'local/quantization'], load: () => import('./c12/l3') },
      ],
      loadQuiz: () => import('./c12/quiz'),
    },
  ],
};
