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
        Everything in this course so far has been about text: tokens in, tokens out. Yet the models people use every
        day read screenshots, transcribe meetings, describe videos and draw pictures. The surprising part is how little
        of the machinery changes. A transformer never sees “words” — it sees a <strong>sequence of vectors</strong>.
        Anything you can cut into pieces and turn into vectors of width <M>{'d_{\\text{model}}'}</M> can flow through
        the same attention and MLP blocks you already know. This lesson shows how images, audio and video are turned
        into such sequences, how they are glued onto a language model, what they cost in tokens, and where transformers
        show up in image generation.
      </p>

      <h2>The key idea: a transformer eats any sequence of vectors</h2>
      <p>
        Look again at the decoder from chapter 4. Its first step is an embedding lookup that turns token ids into an{' '}
        <M>{'n \\times d'}</M> matrix. Every layer after that only ever touches that matrix. Attention mixes rows, the
        MLP transforms each row, the residual stream carries them along. Nothing inside the block knows or cares that
        row 17 came from the word “cat”.
      </p>
      <p>
        So to make a model multimodal you need three things:
      </p>
      <ol>
        <li>
          <strong>A tokenizer for the new modality</strong>: a way to cut it into pieces (image patches, audio frames,
          video frames).
        </li>
        <li>
          <strong>An embedding</strong>: a map from each piece to a <M>d</M>-dimensional vector, either a learned
          linear layer on raw values (continuous tokens) or a lookup table over a learned codebook (discrete tokens).
        </li>
        <li>
          <strong>Positions</strong>: attention is permutation-invariant (chapter 4, lesson 2), so the model must be told
          where each piece sits — in 2D for images, in time for audio, in time <em>and</em> 2D for video.
        </li>
      </ol>
      <Callout kind="info" title="Continuous vs discrete tokens">
        Text tokens are discrete: an integer id into a vocabulary. Image patches and audio frames are usually fed in as{' '}
        <strong>continuous</strong> vectors — there is no id, just a projected chunk of pixels. That is fine for{' '}
        <em>input</em>. For <em>output</em> (generating images or speech with next-token prediction) you need a
        softmax over a finite set, so those models first learn a <strong>discrete codebook</strong> and predict code
        ids. Keep this distinction in mind; it decides which architecture is used where.
      </Callout>

      <h2>The Vision Transformer (ViT): images as patches</h2>
      <p>
        The 2020 paper that made this click was titled <em>“An Image is Worth 16×16 Words”</em>. The recipe is almost
        embarrassingly simple:
      </p>
      <ol>
        <li>Resize the image to a fixed size, e.g. 224 × 224 pixels with 3 colour channels.</li>
        <li>
          Cut it into a grid of non-overlapping <strong>patches</strong> of <M>{'P \\times P'}</M> pixels, e.g.{' '}
          <M>{'16 \\times 16'}</M>.
        </li>
        <li>
          Flatten each patch into a vector of <M>{'P \\cdot P \\cdot 3'}</M> numbers and multiply by a learned matrix{' '}
          <M>{'W_E \\in \\mathbb{R}^{(P^2 \\cdot 3) \\times d}'}</M>: the <strong>linear patch embedding</strong>.
        </li>
        <li>Add position embeddings, (optionally) prepend a learned <code>[CLS]</code> token, and run a standard
          transformer encoder — bidirectional attention, no causal mask.</li>
      </ol>

      <h3>Worked example: counting tokens</h3>
      <p>For the classic ViT-B/16 (“Base”, patch size 16, <M>{'d = 768'}</M>):</p>
      <MB>{'\\text{patches} = \\frac{224}{16} \\times \\frac{224}{16} = 14 \\times 14 = 196'}</MB>
      <p>
        Each patch is <M>{'16 \\cdot 16 \\cdot 3 = 768'}</M> raw numbers — coincidentally exactly <M>d</M>, so{' '}
        <M>{'W_E'}</M> is a <M>{'768 \\times 768'}</M> matrix: about 590k parameters, a rounding error next to the
        86M of the whole encoder. With the <code>[CLS]</code> token the sequence is 197 long. Attention over 197
        positions is cheap.
      </p>
      <p>
        Now a realistic photo or screenshot at <strong>1024 × 1024</strong>, with the <M>{'14 \\times 14'}</M> patches
        used by many modern vision encoders (CLIP ViT-L/14, SigLIP, Qwen-VL):
      </p>
      <MB>{'\\left\\lfloor \\tfrac{1024}{14} \\right\\rfloor = 73 \\quad\\Rightarrow\\quad 73 \\times 73 = 5{,}329 \\text{ patches}'}</MB>
      <p>
        (In practice the image is resized to a multiple of 14, e.g. 1022 px, so the grid is exactly 73 × 73.) That is{' '}
        <strong>27× more tokens</strong> than the 224-pixel case, and since attention cost grows with{' '}
        <M>{'n^2'}</M>, roughly <M>{'27^2 \\approx 740\\times'}</M> more attention compute inside the encoder. One
        detailed image costs as many tokens as a ten-page document. This number drives most of the engineering later in
        the lesson.
      </p>

      <h3>The patch embedding is just a strided convolution</h3>
      <p>
        “Flatten each patch, multiply by <M>{'W_E'}</M>” is exactly a 2D convolution with kernel size = stride ={' '}
        <M>P</M> and <M>d</M> output channels, which is how every implementation writes it:
      </p>
      <Code lang="python" title="ViT front end in PyTorch">{`
import torch, torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(self, img=224, patch=16, d=768):
        super().__init__()
        self.proj = nn.Conv2d(3, d, kernel_size=patch, stride=patch)  # = linear map per patch
        self.n = (img // patch) ** 2                                  # 196
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, self.n + 1, d) * 0.02) # learned positions

    def forward(self, x):                      # x: (B, 3, 224, 224)
        x = self.proj(x)                       # (B, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)       # (B, 196, 768)  -- a "sentence" of patches
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)
        return x + self.pos                    # (B, 197, 768) -> standard transformer encoder
`}</Code>
      <p>
        After this point the rest of ViT is the transformer block from chapter 4, unchanged. That is the whole point.
      </p>
      <PyRunner
        title="Patchify an image with NumPy"
        code={`
          import numpy as np
          H = W = 224; P = 16; C = 3
          img = np.random.default_rng(0).random((H, W, C))   # stand-in for a real photo

          # (H, W, C) -> (H/P, P, W/P, P, C) -> (H/P, W/P, P, P, C) -> (N, P*P*C)
          patches = img.reshape(H // P, P, W // P, P, C).transpose(0, 2, 1, 3, 4).reshape(-1, P * P * C)
          print("patches:", patches.shape)                   # (196, 768)

          d = 768
          W_E = np.random.default_rng(1).normal(0, 0.02, (P * P * C, d))
          tokens = patches @ W_E
          print("tokens :", tokens.shape)                    # (196, 768) -- ready for attention

          for side, p in [(224, 16), (336, 14), (448, 14), (1022, 14)]:
              g = side // p
              print(f"{side}px @ {p}px patches -> {g}x{g} = {g*g:,} tokens")
        `}
      />

      <h3>Positions in two dimensions</h3>
      <p>
        The original ViT simply used <strong>learned 1D</strong> position embeddings over the 196 slots in raster order
        (left-to-right, top-to-bottom) — and the model figured out the 2D layout by itself: visualised, the learned
        embeddings of neighbouring patches end up similar both horizontally and vertically. The catch is that a table
        of 196 entries only fits one resolution; for a bigger image you have to <em>interpolate</em> the table as a
        14 × 14 grid, which works but degrades.
      </p>
      <p>
        Modern encoders and VLMs therefore prefer a <strong>2D rotary embedding</strong>: split the head dimensions in
        two halves, rotate one half by the patch’s row index and the other by its column index (RoPE from chapter 4,
        applied per axis). Then <M>{'q \\cdot k'}</M> depends on the <em>relative</em> offset{' '}
        <M>{'(\\Delta \\text{row}, \\Delta \\text{col})'}</M>, and any grid size works out of the box. Qwen2-VL’s{' '}
        <strong>M-RoPE</strong> goes one step further with three components — time, height, width — so text, images
        and video frames share one position scheme.
      </p>

      <h2>CLIP: teaching images and text to share a space</h2>
      <p>
        A ViT trained to classify ImageNet learns 1,000 labels. To be useful next to a language model, a vision
        encoder should instead know that a picture is “a corgi wearing sunglasses on a beach”. OpenAI’s{' '}
        <strong>CLIP</strong> (2021) got there with <strong>contrastive</strong> training on ~400 million
        (image, caption) pairs scraped from the web.
      </p>
      <p>
        Two encoders — a ViT for images and a text transformer for captions — each map their input to a single vector,
        normalised to unit length. Take a batch of <M>N</M> pairs and compute the <M>{'N \\times N'}</M> matrix of
        cosine similarities. The <M>N</M> diagonal entries are the true pairs; the <M>{'N^2 - N'}</M> off-diagonal
        entries are negatives. The loss is cross-entropy in both directions: each image must pick its own caption out
        of <M>N</M>, and each caption its own image.
      </p>
      <MB>{'\\mathcal{L} = -\\frac{1}{2N} \\sum_{i=1}^{N} \\left[ \\log \\frac{e^{s_{ii}/\\tau}}{\\sum_j e^{s_{ij}/\\tau}} + \\log \\frac{e^{s_{ii}/\\tau}}{\\sum_j e^{s_{ji}/\\tau}} \\right], \\qquad s_{ij} = \\mathbf{u}_i \\cdot \\mathbf{v}_j'}</MB>
      <Code lang="python" title="The CLIP loss (InfoNCE) in a few lines">{`
img = F.normalize(image_encoder(images), dim=-1)    # (N, 512)
txt = F.normalize(text_encoder(captions), dim=-1)   # (N, 512)
logits = img @ txt.T / tau                          # (N, N) cosine similarities, tau learned (~0.01)
labels = torch.arange(N)                            # the right answer is the diagonal
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
`}</Code>
      <p>
        CLIP used batches of 32,768, so every image competes against 32,767 wrong captions — large batches make the
        task hard and the embeddings sharp. The result is a shared <strong>embedding space</strong> where “photo of a
        dog” lands near photos of dogs. This is the same kind of embedding space as the text embeddings used for
        retrieval in chapter 11’s RAG lesson, just spanning two modalities: you can search a photo library with a text
        query by nearest-neighbour lookup, or classify zero-shot by embedding “a photo of a {'{label}'}” for every label
        and picking the closest.
        <Help title="SigLIP: the sigmoid variant">
          <p>
            The softmax in CLIP’s loss normalises over the whole batch, which needs an all-gather of every embedding
            across GPUs. Google’s <strong>SigLIP</strong> replaces it with an independent binary question per pair —
            “do image <M>i</M> and caption <M>j</M> match?” — scored with a sigmoid. Each of the <M>{'N^2'}</M> entries
            is its own logistic regression, so there is no global normalisation, it scales to huge batches more
            cheaply and works better at small ones. SigLIP / SigLIP 2 encoders are now the default vision tower in many
            open VLMs.
          </p>
        </Help>
      </p>
      <Callout kind="tip" title="Why CLIP-style encoders feed VLMs">
        A contrastively trained encoder already organises its patch features around concepts that language describes.
        Its <em>patch-level</em> outputs (not just the pooled vector) are a rich, semantic description of the image —
        exactly what a language model needs as input.
      </Callout>

      <h2>Vision-language models: bolting eyes onto an LLM</h2>
      <p>
        The dominant recipe, popularised by <strong>LLaVA</strong> (2023), has three parts:
      </p>
      <ol>
        <li>
          A pretrained <strong>vision encoder</strong> (CLIP ViT-L/14 at 336 px in LLaVA-1.5) produces one feature
          vector per patch: <M>{'24 \\times 24 = 576'}</M> vectors of width 1024.
        </li>
        <li>
          A small <strong>projector</strong> (adapter) — in LLaVA-1.5 a two-layer MLP — maps each 1024-dim feature to the
          LLM’s embedding width, e.g. 4096. After this the patches <em>are</em> “words” as far as the LLM is concerned:
          vectors living in its token-embedding space.
        </li>
        <li>
          The <strong>LLM</strong> receives the sequence{' '}
          <code>[system/text tokens] [576 image embeddings] [question tokens]</code> and is trained with ordinary
          next-token loss on the text answer. Image positions get no loss — the model never predicts pixels.
        </li>
      </ol>
      <Code lang="python" title="LLaVA-style forward pass (sketch)">{`
feats = vision_encoder(pixels)            # (576, 1024)  patch features, encoder often frozen
img_emb = projector(feats)                # (576, 4096)  MLP: Linear -> GELU -> Linear
txt_emb = llm.embed(token_ids)            # (T, 4096)
# splice image embeddings in where the <image> placeholder token sits
x = torch.cat([txt_emb[:k], img_emb, txt_emb[k+1:]], dim=0)
logits = llm.transformer(x)               # causal decoder as usual; loss only on answer tokens
`}</Code>
      <p>
        Training is usually staged: first train <em>only the projector</em> on image–caption pairs so the two spaces
        line up (cheap — a few million parameters), then unfreeze the LLM (and sometimes the encoder) for visual
        instruction tuning on conversations about images (chapter 9’s SFT, with pictures). Because the expensive parts
        are reused, a decent VLM can be built on a modest budget, which is why this recipe is everywhere: LLaVA, Qwen-VL,
        InternVL, Pixtral, Gemma 3 and many more are variations on it.
      </p>
      <p>
        Some designs replace the MLP with <strong>cross-attention</strong> layers inserted into the LLM (Flamingo,
        Llama 3.2 Vision): text tokens attend to image features without the image occupying slots in the main
        sequence. That keeps the context short but adds new layers to train; the simple “prefix tokens” approach has
        mostly won in open models.
      </p>

      <h3>Late fusion vs native early fusion</h3>
      <p>
        The adapter approach is <strong>late fusion</strong>: two separately pretrained models stitched together. The
        alternative is a <strong>natively multimodal</strong>, <strong>early-fusion</strong> model trained from the
        start on interleaved text, images (and often audio) in one token stream. Meta’s Chameleon is the clean public
        example: images are converted by a VQ tokenizer into 1,024 discrete codes from an 8,192-entry codebook, those
        codes are added to the vocabulary, and a single transformer is pretrained on mixed sequences — so it can both
        read <em>and generate</em> images token by token. Frontier assistants such as GPT-4o and Gemini are described
        by their makers as natively multimodal, trained jointly across modalities, although their exact internals are
        not public.
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>late fusion (encoder + projector)</th>
            <th>early fusion (native)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>image representation</td>
            <td>continuous patch features</td>
            <td>often discrete codes in a shared vocabulary (or patches from step 0)</td>
          </tr>
          <tr>
            <td>training cost</td>
            <td>low — reuses a pretrained LLM and encoder</td>
            <td>high — full pretraining on multimodal data</td>
          </tr>
          <tr>
            <td>can output images?</td>
            <td>no (needs a separate generator)</td>
            <td>yes, if images are discrete tokens</td>
          </tr>
          <tr>
            <td>cross-modal reasoning</td>
            <td>good, bounded by what the encoder kept</td>
            <td>deeper integration, every layer sees both from the start</td>
          </tr>
        </tbody>
      </table>

      <h2>Resolution, tiling and the token bill</h2>
      <p>
        A 336 px encoder cannot read the small print on a screenshot. Resizing a 1920 × 1080 screen to 336 × 336
        blurs text into mush and squashes the aspect ratio. Two fixes are common:
      </p>
      <ul>
        <li>
          <strong>Tiling (“AnyRes”)</strong>: cut the high-resolution image into encoder-sized tiles, encode each tile
          separately, and add one low-resolution thumbnail of the whole image for global context. LLaVA-NeXT,
          InternVL and many others do this. OpenAI documented the same idea for its API: a high-detail image is scaled
          and split into 512 px tiles, billed at 170 tokens per tile plus 85 for the overview.
        </li>
        <li>
          <strong>Native dynamic resolution</strong>: train the encoder with 2D RoPE so it accepts any grid of
          patches, then feed the image at (close to) its real size and aspect ratio (Qwen2-VL, Pixtral). To keep the
          count manageable, neighbouring <M>{'2 \\times 2'}</M> patch features are usually <strong>merged</strong>{' '}
          (concatenated and projected) into one LLM token, a 4× reduction.
        </li>
      </ul>
      <p>Put numbers on it for our 1024 × 1024 image at 14 px patches:</p>
      <table>
        <thead>
          <tr>
            <th>scheme</th>
            <th>LLM tokens</th>
            <th>≈ equivalent text</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>single 336 px view (LLaVA-1.5)</td>
            <td>576</td>
            <td>a page</td>
          </tr>
          <tr>
            <td>native 73 × 73 grid, no merging</td>
            <td>5,329</td>
            <td>~10 pages</td>
          </tr>
          <tr>
            <td>same, 2 × 2 merge (≈ 36 × 36)</td>
            <td>~1,300</td>
            <td>~2–3 pages</td>
          </tr>
          <tr>
            <td>OpenAI-style tiles (scaled to 768 px → 2 × 2 tiles of 512)</td>
            <td>4 × 170 + 85 = 765</td>
            <td>~1.5 pages</td>
          </tr>
        </tbody>
      </table>
      <Callout kind="warn" title="Images are not free">
        Every image token occupies the KV cache and is attended to by every later token, exactly like text (chapter 6).
        A chat with twenty screenshots can quietly consume tens of thousands of tokens of context. Most APIs let you
        pick a “low detail” mode — use it when the image is a photo of a cat rather than a spreadsheet.
      </Callout>

      <h2>Audio: spectrogram frames in, codec tokens out</h2>
      <p>
        Raw audio is a 1D signal sampled 16,000–48,000 times per second — far too many positions to attend over
        directly. Two different tokenisations are used, matching the input/output split from the start of the lesson.
      </p>
      <h3>Listening: a Whisper-style encoder</h3>
      <p>
        OpenAI’s <strong>Whisper</strong> turns speech into text with a plain encoder–decoder transformer. The audio
        is first converted to a <strong>log-mel spectrogram</strong>: slide a 25 ms window in 10 ms steps, take the
        Fourier transform, and pool the frequencies into 80 mel bins (128 in the latest version) spaced like human
        pitch perception. Each 10 ms step is one column — a “patch” of sound.
      </p>
      <MB>{'30\\,\\text{s} \\div 10\\,\\text{ms} = 3{,}000 \\text{ frames} \\;\\xrightarrow{\\text{2 convs, stride 2}}\\; 1{,}500 \\text{ encoder positions}'}</MB>
      <p>
        That is 50 positions per second of audio. The encoder output is attended to by a text decoder via
        cross-attention, which emits the transcript. Audio-understanding LLMs (Qwen-Audio and friends) reuse exactly
        the VLM recipe: Whisper-like encoder → projector (often with further pooling, to ~12–25 tokens/s) → LLM.
      </p>
      <h3>Speaking: discrete audio codec tokens</h3>
      <p>
        To <em>generate</em> speech with next-token prediction you need a finite vocabulary of sounds. Neural audio
        codecs (SoundStream, EnCodec, Mimi) learn one: a convolutional encoder compresses the waveform to a low frame
        rate, and <strong>residual vector quantization (RVQ)</strong> encodes each frame as a stack of codebook ids —
        the first codebook captures the coarse sound, each next one quantizes the remaining error. A decoder turns the
        codes back into a waveform.
      </p>
      <p>
        Kyutai’s Mimi codec (used in the Moshi voice model) runs at 12.5 frames per second with 8 codebooks, i.e. 100
        codes per second, about 1.1 kbit/s. The language model predicts these codes like text tokens (typically the
        first codebook per step, with a small depth model filling in the rest), and the codec decoder plays them.
        This is what lets speech-to-speech assistants listen and answer without a separate text-to-speech stage, and
        keep tone, laughter and interruptions.
        <Help title="Why RVQ instead of one big codebook?">
          <p>
            To get good audio quality from a single codebook per frame you would need an astronomically large
            vocabulary. With RVQ, 8 codebooks of 2,048 entries give <M>{'2048^8 = 2^{88}'}</M> possible frames while
            each softmax is only 2,048 wide. You can also drop the finer codebooks for a lower bitrate — quality
            degrades gracefully.
          </p>
        </Help>
      </p>

      <h2>Video: frames × patches</h2>
      <p>
        Video is a sequence of images, so the naive token count is frames × patches per frame — and it explodes:
      </p>
      <MB>{'60\\,\\text{s} \\times 24\\,\\tfrac{\\text{frames}}{\\text{s}} \\times 196\\,\\tfrac{\\text{tokens}}{\\text{frame}} \\approx 282{,}000 \\text{ tokens per minute}'}</MB>
      <p>
        Even at a modest 224 px per frame, one minute would fill a large context window. Real systems cut this in three
        ways: <strong>sample sparsely</strong> (1–2 frames per second is typical — Gemini’s API documents about 1 fps
        and a few hundred tokens per frame), <strong>pool spatially</strong> (merge patches more aggressively than for
        stills), and <strong>merge in time</strong> — Qwen2-VL encodes 2 consecutive frames as one “tubelet” of{' '}
        <M>{'2 \\times 14 \\times 14'}</M> pixels, halving the count, with M-RoPE giving each token a (time, row,
        column) position. Even so, an hour of video is on the order of a million tokens, which is why long-video
        understanding was one of the motivations for million-token contexts and the efficient attention of chapter 7.
      </p>

      <h2>Generating images: diffusion and autoregressive tokens</h2>
      <p>Output is harder than input, and two families compete.</p>
      <ul>
        <li>
          <strong>Diffusion</strong>: start from pure noise and run a network many times (20–50 steps), each step
          predicting the noise (or the “velocity” in flow matching) to remove, conditioned on the text prompt via a
          text encoder. It usually works in the compressed <em>latent</em> space of an autoencoder — a 1024 px image
          becomes a 128 × 128 × 4–16 latent. Every pixel is refined in parallel at each step.
        </li>
        <li>
          <strong>Autoregressive image tokens</strong>: a VQ tokenizer turns images into a grid of discrete codes, and a
          decoder-only transformer predicts them one by one in raster order, exactly like text (Parti, Chameleon). This
          fits naturally into an early-fusion LLM that can write and draw in the same stream, but generating thousands
          of tokens sequentially is slow.
        </li>
      </ul>
      <p>
        Where are the transformers? Early latent-diffusion models (Stable Diffusion 1–2) used a convolutional U-Net
        with cross-attention to the prompt. The <strong>Diffusion Transformer (DiT)</strong> replaced the U-Net with —
        you guessed it — a ViT over patches of the noisy latent, with the timestep and conditioning injected via
        adaptive LayerNorm. DiTs scale predictably like LLMs do, and today’s leading image and video generators (Stable
        Diffusion 3 and FLUX with their MMDiT blocks that jointly attend over text and image tokens, and Sora-style
        video models over spacetime patches) are transformer-based. The line between the families keeps blurring:
        some systems use an LLM to plan autoregressively and a diffusion head to render.
      </p>
      <Callout kind="info" title="The one-sentence summary">
        Cut the signal into pieces, embed each piece as a vector, tell the model where it sits — and the same
        transformer you built in chapter 4 can read pictures, hear speech, watch video, and (with a discrete codebook or
        a diffusion head) produce them too. The cost is measured in tokens, and media is token-hungry.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'A ViT with $14 \\times 14$ patches processes a $448 \\times 448$ image. How many patch tokens does it produce?',
    options: ['$1{,}024$', '$196$', '$2{,}048$', '$3{,}136$'],
    answer: 0,
    explain: '$448 / 14 = 32$ patches per side, so $32 \\times 32 = 1{,}024$ patches. $196$ is the $224$ px / $16$ px case; $3{,}136$ would be $448/8$ squared.',
  },
  {
    type: 'mcq',
    prompt: 'In CLIP training with a batch of $N$ image–caption pairs, what is each image asked to do?',
    options: [
      'Give the highest similarity to its own caption among all $N$ captions in the batch',
      'Generate its caption token by token',
      'Predict the class label of the image out of 1,000 ImageNet classes',
      'Reconstruct its masked patches from the caption',
    ],
    answer: 0,
    explain: 'CLIP is contrastive: the $N \\times N$ similarity matrix is trained with cross-entropy so that the diagonal (true pairs) wins in each row and column. The other $N-1$ captions serve as negatives, which is why large batches help.',
  },
  {
    type: 'mcq',
    prompt: 'In a LLaVA-style vision-language model, what does the projector (adapter) do?',
    options: [
      'Maps each vision-encoder patch feature into the LLM’s token-embedding space so the LLM can treat it like a word embedding',
      'Converts the image into discrete codebook ids added to the vocabulary',
      'Cuts the image into tiles of the encoder’s native resolution',
      'Decodes the LLM’s output back into pixels',
    ],
    answer: 0,
    explain: 'The projector (a small MLP in LLaVA-1.5, e.g. 1024 → 4096) aligns the two spaces. The image stays continuous; discrete image codes are the early-fusion / generation approach, and tiling happens before the encoder.',
  },
  {
    type: 'mcq',
    prompt: 'Why do speech-to-speech models predict **discrete codec tokens** for their audio output rather than spectrogram frames like a Whisper encoder consumes?',
    options: [
      'Next-token prediction needs a softmax over a finite vocabulary; a learned codec (with RVQ) provides one and can decode it back to a waveform',
      'Spectrograms cannot represent human speech accurately',
      'Codec tokens are always fewer than text tokens for the same content',
      'Transformers cannot accept continuous vectors as input',
    ],
    answer: 0,
    explain: 'Continuous inputs are fine for reading (Whisper, ViT), but generating with cross-entropy needs discrete targets. Codecs like Mimi compress audio to ~12.5 frames/s with a few codebooks per frame, and their decoder turns predicted codes back into sound.',
  },
];
