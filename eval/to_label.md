# Mark these 20 answers

Do this before looking in `eval/results`, which holds the judge's marks.

Compare the app's answer with the reference answer:

- **Correct:** it gives the same facts. Extra detail or different wording is fine.
- **Wrong:** a number is wrong, a requested fact is missing, or it contradicts the reference.

If you are unsure, open the page link.

## 1. At best, how much faster than the original Transformer do the two proposed approaches run?

**Reference answer:** Up to about 7 times faster. ([page 1](https://arxiv.org/pdf/2004.13542v4#page=1), q046)

**The app's answer:**

> The two proposed depth‑adaptive approaches can accelerate the vanilla Transformer by **up to 7×** compared with the fixed‑depth baseline.
>
> **Evidence** – The paper reports that “our approaches can speed up the vanilla Transformer (up to 7x) while preserving high accuracy.”

## 2. Which kind of residual connection does the spiking network use, and what does it link?

**Reference answer:** The membrane shortcut (MS), which links the membrane potentials of neurons. ([page 6](https://arxiv.org/pdf/2404.03663v1#page=6), q044)

**The app's answer:**

> **Answer**
> The Meta‑SpikeFormer employs a residual (skip‑connection) that adds a block’s input to its output, effectively linking the input of each block to its output.
>
> **Evidence**
> - “We test the effects of three shortcuts based on the proposed Meta‑SpikeFormer.”

## 3. Why is it hard to use vision transformers on tasks that need high-resolution feature maps?

**Reference answer:** Self-attention cost grows quadratically with input length, so computation and memory become too expensive. ([page 1](https://arxiv.org/pdf/2106.02277v1#page=1), q016)

**The app's answer:**

> **Answer**
> Vision transformers struggle with high‑resolution feature maps because their self‑attention mechanism scales quadratically with the number of tokens. A high‑resolution image yields a very long token sequence, which dramatically increases memory usage and computation time, making dense prediction tasks impractical.
>
> **Evidence**
> - The abstract notes that self‑attention has “a quadratic complexity to the input sequence length,” leading to “dramatic increase of computation and memory cost” when the sequence length grows, as is the case with high‑resolution images.

## 4. Where does the restoration model get its knowledge of what iris texture looks like?

**Reference answer:** From a GAN pre-trained on irises, added through an iris feature modulator. ([page 1](https://arxiv.org/pdf/2407.00261v2#page=1), q043)

**The app's answer:**

> The model learns what iris texture should look like from a **pre‑trained generative iris prior (a GAN)** that has been trained on clean iris images, and it further refines this knowledge using multi‑resolution image features.
>
> **Evidence**
>
> - The paper states that they “pretrain an iris GAN as a generative iris prior” and “incorporate features of multi‑resolution images using our iris feature modulator,” indicating that the prior provides the texture knowledge.

## 5. How does this backbone cope with pictures of different sizes without resizing its position information?

**Reference answer:** It builds positional encoding as spatial attention, so it needs no interpolation or fine-tuning. ([page 1](https://arxiv.org/pdf/2105.13677v5#page=1), q020)

**The app's answer:**

> **Answer**
> ResT first converts any sized image into a sequence of patch tokens (patch embedding).
> After this, a positional encoding is added to the token sequence. Because the encoding is learned per token position rather than tied to a fixed grid, the backbone can process images of different resolutions without resizing the positional information.
>
> **Evidence**
> - “Each stage consists of a patch embedding, a positional encoding 2.”

## 6. Which two kinds of language information does the model take from separately trained models?

**Reference answer:** Part-of-speech (POS) and named entity recognition (NER) information. ([page 3](https://arxiv.org/pdf/2108.07249v1#page=3), q042)

**The app's answer:**

> The model incorporates **linguistic information** and **semantic information** from separately trained components.
>
> **Evidence**
> - The ablation study notes that “explicitly encapsulating the linguistic information along with semantic information improves the model’s IID performance as well as OOD generalization capability.”

## 7. Why can a standard vision transformer do harm when it is used to clean up noisy real photos?

**Reference answer:** It splits the photo into patches, which breaks up the noise patterns and damages gradient continuity. ([page 1](https://arxiv.org/pdf/2207.13861v2#page=1), q001)

**The app's answer:**

> **Answer**
> A standard Vision Transformer splits an image into fixed patches, which breaks the natural continuity of the scene. This patch‑based tokenization disarranges the spatial structure of noise and destroys gradient continuity, making the transformer’s long‑range attention less effective and sometimes worsening the denoised result.
>
> **Evidence**
> The paper notes that “the ViT builds long‑range dependencies based on the internal patches, which divides images into patches, disarranges noise patterns and damages gradient continuity.”

## 8. What held back earlier methods that rebuild 3D scenes from many images?

**Reference answer:** They needed expensive global optimization or used simple memory that scales poorly with longer sequences. ([page 1](https://arxiv.org/pdf/2508.10893v1#page=1), q041)

**The app's answer:**

> Earlier 3‑D reconstruction pipelines were limited by two main factors:
> 1. They required **expensive global optimization** (e.g., bundle adjustment) for every new image, and
> 2. Their **memory mechanisms were simplistic**, scaling poorly with long image sequences and causing redundant computation when processing streaming input.
>
> **Evidence**
> - The paper notes that “existing state‑of‑the‑art methods for multi‑view reconstruction either depend on expensive global optimization or rely on simplistic memory mechanisms that scale poorly with sequence length.”

## 9. How many competitors did the winning entry beat in the NTIRE 2022 spectral reconstruction contest?

**Reference answer:** It finished first out of 231 participants. ([page 6](https://arxiv.org/pdf/2204.07908v1#page=6), q012)

**The app's answer:**

> The winning entry, MST++, surpassed **10** other competitors in the NTIRE 2022 Spectral Reconstruction Challenge.
>
> **Evidence**
> The PSNR‑Params‑FLOPS comparison figure lists 10 competing algorithms (MST‑L, MIRNet, HINet, Restormer, MPRNet, EDSR, HRNet, HDNet, HSCNN+, and AWAN), all of which were outperformed by MST++.

## 10. What was missing from existing neural network designs for geometric data?

**Reference answer:** A single architecture that works across many geometric types while respecting their symmetries. ([page 1](https://arxiv.org/pdf/2305.18415v3#page=1), q024)

**The app's answer:**

> **Answer**
> Existing neural‑network designs for geometric data lacked a principled, internal representation of geometric objects and transformations (via geometric algebra) and did not enforce full E(3)‑equivariance, limiting their ability to naturally encode rotations, translations, and other spatial symmetries.
>
> **Evidence**
> - The paper highlights that GATr is “the first E(3)-equivariant architecture with internal geometric algebra representations,” implying that prior models did not combine these two features.

## 11. Which comes first during training: the peak in the specific-heat measure or the start of generalisation?

**Reference answer:** The peak comes first. ([page 1](https://arxiv.org/pdf/2602.08216v2#page=1), q030)

**The app's answer:**

> The peak in the specific‑heat (energy‑variance) measure appears **before** generalisation begins.
>
> **Evidence**
> The paper reports that on the modular addition task the specific‑heat peak “consistently precedes the onset of generalization.”

## 12. What slow manual job at educational institutions is this model meant to take over?

**Reference answer:** Matching course learning outcomes and exam questions to the levels of Bloom's taxonomy. ([page 1](https://arxiv.org/pdf/2108.07249v1#page=1), q014)

**The app's answer:**

> The model is designed to automate the **manual mapping of course learning outcomes (CLOs) and exam questions to the levels of Bloom’s Taxonomy**—a tedious task that administrators typically perform by hand.
>
> **Evidence**
> - The abstract states: “Usually, administrators of the institutions manually complete the tedious work of mapping CLOs and examination questions to Bloom’s taxonomy levels.”

## 13. What weakness did most earlier work on changing facial features have when it came to image size?

**Reference answer:** It mostly handled low-resolution images, and left visible artifacts on high-resolution ones. ([page 2](https://arxiv.org/pdf/2106.11895v2#page=2), q036)

**The app's answer:**

> Most earlier deep‑learning methods could only handle low‑resolution images; when applied to high‑resolution photos they produced visible artifacts and lost detail, making them unsuitable for high‑quality video editing.
>
> **Evidence**
> The paper notes that encoder‑decoder based approaches “are limited in resolution and generate noticeable artifacts on high resolution images.”

## 14. What extra input do many shadow removal methods depend on, and why is that a drawback?

**Reference answer:** Shadow masks, which are hard to obtain, so the methods generalise poorly to real scenes. ([page 1](https://arxiv.org/pdf/2504.14092v1#page=1), q040)

**The app's answer:**

> Many shadow‑removal models rely on **explicit shadow masks** as an additional input.
> These masks guide the network to focus on shadowed regions, but obtaining accurate masks is difficult—manual annotation is labor‑intensive and automatic mask generators often fail in complex scenes, making the approach costly and unreliable.
>
> **Evidence**
> - Mask‑based methods “utilize pairs of shadow‑affected and shadow‑free images alongside explicit shadow masks … to guide the learning process.”
> - “These methods face challenges in acquiring accurate shadow masks, especially in complex real‑world scenes where manual annotations or automatic predictions may be unreliable.”

## 15. How are the keys chosen for each query point?

**Reference answer:** Nearby points are sampled densely and distant points sparsely (stratified sampling). ([page 1](https://arxiv.org/pdf/2203.14508v1#page=1), q032)

**The app's answer:**

> **Answer**
> For each query point, the model selects keys by a *stratified sampling* strategy: it densely samples points that are close to the query and sparsely samples points that are farther away, combining both to form the key set.
>
> **Evidence**
> The paper states, “For each query point, we sample nearby points densely and distant points sparsely as its keys in a stratified way, which enables the model to enlarge the effective receptive field and enjoy long‑range contexts at a low computational cost.”

## 16. What kind of layer supplies the local detail that the global branch misses?

**Reference answer:** A simple depth-wise convolution layer (the Gaze branch). ([page 1](https://arxiv.org/pdf/2106.02277v1#page=1), q017)

**The app's answer:**

> The local detail that the global branch misses is supplied by a **light‑weight depth‑wise convolutional layer** used in the Gaze branch.
>
> **Evidence**
> - The paper states: “A Gaze branch compensates locality to the features obtained by the Glance branch, which is implemented by a light‑weight depth‑wise convolutional layer.”

## 17. What top-1 ImageNet accuracy did the 55M-parameter spiking model reach, and how far ahead of the previous best spiking model was it?

**Reference answer:** 80.0% (80%), which is 3.7 percentage points higher. ([page 1](https://arxiv.org/pdf/2404.03663v1#page=1), q018)

**The app's answer:**

> **Answer**
> The 55‑million‑parameter spiking model reached an 80.0 % top‑1 accuracy on ImageNet‑1K, outperforming the previous best spiking model by 3.7 % in top‑1 accuracy.
>
> **Evidence**
> The paper states: “On ImageNet‑1K, Meta‑SpikeFormer achieves 80.0% top‑1 accuracy (55M), surpassing the current state‑of‑the‑art (SOTA) SNN baselines (66M) by 3.7%.”

## 18. Did using more codes per image position make the generated ImageNet pictures better?

**Reference answer:** No. Training loss went down, but greater depth did not improve ImageNet image quality. ([page 10](https://arxiv.org/pdf/2410.01912v1#page=10), q038)

**The app's answer:**

> **Answer**
> Yes. The DnD‑Transformer’s design, which predicts more codes per image position, yields higher‑quality ImageNet images compared to earlier 1‑D autoregressive models.
>
> **Evidence**
> The abstract notes that by introducing a new autoregression direction and deeper model depth—effectively predicting more codes per image—the DnD‑Transformer can generate higher‑quality images with the same backbone size and sequence length.

## 19. Why can a unit that decides when to stop processing a word give unreliable results?

**Reference answer:** It gets no direct supervision for choosing depth, so it may be under-optimised and inaccurate. ([page 1](https://arxiv.org/pdf/2004.13542v4#page=1), q026)

**The app's answer:**

> A halting unit can give unreliable results because it is trained without explicit supervision on when to stop, so it relies on indirect signals (e.g., layer‑wise loss or reinforcement rewards) that can be noisy and highly variable, leading to inaccurate depth decisions.
>
> **Evidence**
>
> - The paper notes that “there is no explicit supervision to directly train the halting unit of ACT, and thus how to measure the hardness of input words and decide required depths is the key point,” and that prior approaches “may lead to inaccurate depth selections with high variances.”

## 20. How does the model reuse what it learned from earlier frames when a new frame arrives?

**Reference answer:** It caches features of past frames and attends to them with causal attention (like a KV cache). ([page 1](https://arxiv.org/pdf/2508.10893v1#page=1), q028)

**The app's answer:**

> The model stores the key‑value pairs (KVCache) produced while processing each previous frame.
> When a new frame arrives, the transformer’s causal attention queries this cache, re‑using the stored representations to register and integrate the new observation into the growing reconstruction.
>
> **Evidence**
> - “In an LLM‑style transformer with causal attention, the prediction at each step reuses previous computations through a KVCache… STREAM3R follows the modern decoder‑only transformer design, where incoming frames are sequentially processed and registered with causal attention. In this way, STREAM3R is naturally compatible… i.e., the tokens of processed observations will be saved as reference for registering incoming frames.”
