# Questions to review

Check three things: is the question clear, is the answer right, and is the quote on that page?
The quotes are copied from extracted PDF text, so broken words such as "param- eters" are expected.

Reply with, for example: `approve all except q005, q012`, then say what is wrong with those.

For questions marked **not answered**, check that the paper really does not say.

## Development questions

### q001 (problem) - approved

**Paper:** [DnSwin: Toward Real-World Denoising via Continuous Wavelet Sliding-Transformer](https://arxiv.org/pdf/2207.13861v2)

**Question:** Why can a standard vision transformer do harm when it is used to clean up noisy real photos?

**Answer:** It splits the photo into patches, which breaks up the noise patterns and damages gradient continuity.

- [Page 1](https://arxiv.org/pdf/2207.13861v2#page=1): "divides images into patches, disarranges noise patterns and damages gradient continuity."

### q002 (method) - approved

**Paper:** [Degradation-Aware Unfolding Half-Shuffle Transformer for Spectral Compressive Imaging](https://arxiv.org/pdf/2205.10102v3)

**Question:** What inputs does the unfolding framework use to work out the parameters that steer each iteration?

**Answer:** The compressed image (measurement) and the physical mask.

- [Page 1](https://arxiv.org/pdf/2205.10102v3#page=1): "eters from the compressed image and physical mask, and then uses these parameters to control each iteration."

- [Page 2](https://arxiv.org/pdf/2205.10102v3#page=2): "ters from the degraded compressed measurement and the physical mask used in the modulation."

- [Page 8](https://arxiv.org/pdf/2205.10102v3#page=8): "uses the parameters estimated from the compressed measurement and physical mask in the CASSI system to direct the iterative"

### q003 (method) - approved

**Paper:** [DnSwin: Toward Real-World Denoising via Continuous Wavelet Sliding-Transformer](https://arxiv.org/pdf/2207.13861v2)

**Question:** Which loss function was used for training in place of L1?

**Answer:** The Charbonnier loss.

- [Page 15](https://arxiv.org/pdf/2207.13861v2#page=15): "Instead of using the L1 loss, our model is optimized with the robust Char- bonnier loss [51] to better handle outliers"

### q004 (results) - approved

**Paper:** [Music Transformer](https://arxiv.org/pdf/1809.04281v3)

**Question:** In practice, how much quicker is the memory-efficient relative attention at a sequence length of 650?

**Answer:** About 6 times faster.

- [Page 4](https://arxiv.org/pdf/1809.04281v3#page=4): "in practice our method is 6x faster at length 650."

### q005 (results) - approved

**Paper:** [A Spark of Vision-Language Intelligence: 2-Dimensional Autoregressive Transformer for Efficient Finegrained Image Generation](https://arxiv.org/pdf/2410.01912v1)

**Question:** By how much did the largest model improve FID and IS over the autoregressive baseline on ImageNet 256x256?

**Answer:** Up to 1.54 better FID and 82.6 better IS (XXL model, cfg=2).

- [Page 4](https://arxiv.org/pdf/2410.01912v1#page=4): "achieving up to 1.54 FID and 82.6 IS improvements (XXL model, cfg=2) without"

### q006 (dataset) - approved

**Paper:** [A Spark of Vision-Language Intelligence: 2-Dimensional Autoregressive Transformer for Efficient Finegrained Image Generation](https://arxiv.org/pdf/2410.01912v1)

**Question:** How many pictures of rendered text were made from English Wikipedia?

**Answer:** 2.4 million images.

- [Page 7](https://arxiv.org/pdf/2410.01912v1#page=7): "automatically rendered from a portion of English wikipedia (Foundation), consisting of 2.4M images. Each"

### q007 (dataset) - approved

**Paper:** [Degradation-Aware Unfolding Half-Shuffle Transformer for Spectral Compressive Imaging](https://arxiv.org/pdf/2205.10102v3)

**Question:** In the simulated experiments, which data was used for training and which for testing?

**Answer:** CAVE for training and 10 scenes from KAIST for testing.

- [Page 6](https://arxiv.org/pdf/2205.10102v3#page=6): "the CAVE dataset is adopted as the training set while 10 scenes from the KAIST dataset are selected for testing. Real"

### q008 (table) - approved

**Paper:** [Music Transformer](https://arxiv.org/pdf/1809.04281v3)

**Question:** What validation NLL did the LSTM-based Performance RNN reach on the piano competition data?

**Answer:** 1.969.

- [Page 7](https://arxiv.org/pdf/1809.04281v3#page=7): "Model variation Validation NLL PERFORMANCE RNN (LSTM) (3L, 1024hs) 1.969 LSTM with attention (3L,"

### q009 (table) - approved

**Paper:** [Degradation-Aware Unfolding Half-Shuffle Transformer for Spectral Compressive Imaging](https://arxiv.org/pdf/2205.10102v3)

**Question:** In the comparison of unfolding frameworks, what PSNR did the ADMM version get?

**Answer:** 35.52 dB.

- [Page 9](https://arxiv.org/pdf/2205.10102v3#page=9): "Framework DNU [43] ADMM [46] GAP [45] DAUF PSNR 34.62 35.52 35.58 37.21"

### q010 (unanswerable) - approved

**Paper:** [A Latent Transformer for Disentangled Face Editing in Images and Videos](https://arxiv.org/pdf/2106.11895v2)

**Question:** How many GPU hours did it take to train the face-editing model?

**Answer:** not answered in the paper

### q011 (unanswerable) - approved

**Paper:** [Music Transformer](https://arxiv.org/pdf/1809.04281v3)

**Question:** How well does the model perform when it generates jazz guitar solos?

**Answer:** not answered in the paper

## Test questions

### q012 (results) - approved

**Paper:** [MST++: Multi-stage Spectral-wise Transformer for Efficient Spectral Reconstruction](https://arxiv.org/pdf/2204.07908v1)

**Question:** How many competitors did the winning entry beat in the NTIRE 2022 spectral reconstruction contest?

**Answer:** It finished first out of 231 participants.

- [Page 6](https://arxiv.org/pdf/2204.07908v1#page=6): "our method won the championship out of 231 participants, suggesting"

### q013 (dataset) - approved

**Paper:** [MST++: Multi-stage Spectral-wise Transformer for Efficient Spectral Reconstruction](https://arxiv.org/pdf/2204.07908v1)

**Question:** How many image pairs did the challenge provide, and how were they divided?

**Answer:** 1000 RGB-HSI pairs, split 18:1:1 into training, validation and test.

- [Page 6](https://arxiv.org/pdf/2204.07908v1#page=6): "Challenge contains 1000 RGB-HSI pairs. This dataset is split into train, valid, and test subsets in proportional to 18:1:1. Each HSI at size of 482×512"

### q014 (problem) - approved

**Paper:** [BloomNet: A Robust Transformer based model for Bloom's Learning Outcome Classification](https://arxiv.org/pdf/2108.07249v1)

**Question:** What slow manual job at educational institutions is this model meant to take over?

**Answer:** Matching course learning outcomes and exam questions to the levels of Bloom's taxonomy.

- [Page 1](https://arxiv.org/pdf/2108.07249v1#page=1): "administrators of the institutions manually complete the te- dious work of mapping CLOs and examina- tion questions to Bloom’s taxonomy"

- [Page 3](https://arxiv.org/pdf/2108.07249v1#page=3): "teachers and accreditation organizations manually classify course learning outcomes (CLOs) and questions on distinct levels of cognitive domain. This is time- consuming and usually leads"

### q015 (dataset) - approved

**Paper:** [BloomNet: A Robust Transformer based model for Bloom's Learning Outcome Classification](https://arxiv.org/pdf/2108.07249v1)

**Question:** How large is the first of the two question collections used for evaluation?

**Answer:** 600 open-ended questions.

- [Page 4](https://arxiv.org/pdf/2108.07249v1#page=4): "First dataset was proposed in (Yahya et al., 2012) which comprises 600 open- ended questions. The"

### q016 (problem) - approved

**Paper:** [Glance-and-Gaze Vision Transformer](https://arxiv.org/pdf/2106.02277v1)

**Question:** Why is it hard to use vision transformers on tasks that need high-resolution feature maps?

**Answer:** Self-attention cost grows quadratically with input length, so computation and memory become too expensive.

- [Page 1](https://arxiv.org/pdf/2106.02277v1#page=1): "has a quadratic complexity to the input sequence length. This leads to a dramatic increase of computation and memory cost with the increase of sequence"

- [Page 4](https://arxiv.org/pdf/2106.02277v1#page=4): "quadratic to N: Ω(MSA) = 4NC2 + 2N 2C. (4) For ViTs that only work on 16× down-sampled feature maps (i.e., P = 16), the computation cost is affordable, since"

- [Page 4](https://arxiv.org/pdf/2106.02277v1#page=4): "feature maps can easily lead to the problem of out-of-memory (OOM), and extremely high computational cost. Although some"

### q017 (method) - approved

**Paper:** [Glance-and-Gaze Vision Transformer](https://arxiv.org/pdf/2106.02277v1)

**Question:** What kind of layer supplies the local detail that the global branch misses?

**Answer:** A simple depth-wise convolution layer (the Gaze branch).

- [Page 1](https://arxiv.org/pdf/2106.02277v1#page=1): "Gaze branch is implemented by a simple depth-wise convolutional layer, which compensates local image context to the features obtained by"

- [Page 2](https://arxiv.org/pdf/2106.02277v1#page=2): "Gaze branch compensates locality to the features obtained by the Glance branch, which is imple- mented by a light-weight depth-wise convolutional layer. A merging"

- [Page 3](https://arxiv.org/pdf/2106.02277v1#page=3): "Gaze branch, where a depth-wise convolutional layer is adopted to capture the local"

### q018 (results) - approved

**Paper:** [Spike-driven Transformer V2: Meta Spiking Neural Network Architecture Inspiring the Design of Next-generation Neuromorphic Chips](https://arxiv.org/pdf/2404.03663v1)

**Question:** What top-1 ImageNet accuracy did the 55M-parameter spiking model reach, and how far ahead of the previous best spiking model was it?

**Answer:** 80.0% (80%), which is 3.7 percentage points higher.

- [Page 1](https://arxiv.org/pdf/2404.03663v1#page=1): "achieves 80.0% top-1 accuracy (55M), surpassing the current state-of-the-art (SOTA) SNN baselines (66M) by 3.7%. This is the first direct"

- [Page 2](https://arxiv.org/pdf/2404.03663v1#page=2): "achieve 80% for the first time, which is 3.7% higher than the current SOTA baseline but with 17%"

- [Page 10](https://arxiv.org/pdf/2404.03663v1#page=10): "to 80%, which is 3.7% higher than the prior SOTA result with 17%"

### q019 (dataset) - approved

**Paper:** [Spike-driven Transformer V2: Meta Spiking Neural Network Architecture Inspiring the Design of Next-generation Neuromorphic Chips](https://arxiv.org/pdf/2404.03663v1)

**Question:** How many classes and samples are in the event-camera dataset for recognising human activities?

**Answer:** 300 classes and 107,646 samples (HAR-DVS).

- [Page 7](https://arxiv.org/pdf/2404.03663v1#page=7): "dataset currently, containing 300 classes and 107,646 samples,"

### q020 (method) - approved

**Paper:** [ResT: An Efficient Transformer for Visual Recognition](https://arxiv.org/pdf/2105.13677v5)

**Question:** How does this backbone cope with pictures of different sizes without resizing its position information?

**Answer:** It builds positional encoding as spatial attention, so it needs no interpolation or fine-tuning.

- [Page 1](https://arxiv.org/pdf/2105.13677v5#page=1): "Positional encoding is constructed as spatial attention, which is more ﬂexible and can tackle with input images of arbitrary size without interpolation or ﬁne-tune; (3)"

- [Page 3](https://arxiv.org/pdf/2105.13677v5#page=3): "the proposed method is more ﬂexible and can process input images of arbitrary size without interpolation or ﬁne-tune."

### q021 (table) - approved

**Paper:** [ResT: An Efficient Transformer for Visual Recognition](https://arxiv.org/pdf/2105.13677v5)

**Question:** How many images per second can the smallest ResT model process on one V100 GPU?

**Answer:** 1246 images per second (ResT-Lite).

- [Page 7](https://arxiv.org/pdf/2105.13677v5#page=7): "ResT-Lite (Ours) 10.49 1.4 1246 77.2 (↑7.5) 93.7"

### q022 (table) - approved

**Paper:** [Generative Iris Prior Embedded Transformer for Iris Restoration](https://arxiv.org/pdf/2407.00261v2)

**Question:** What AUC and inference time are reported for DeblurGANv2?

**Answer:** AUC 0.9890 and 15 ms.

- [Page 4](https://arxiv.org/pdf/2407.00261v2#page=4): "DeblurGANv2 0.9890 0.0492 0.6995 0.8659 0.9753 32.86 0.8785 15ms"

### q023 (unanswerable) - approved

**Paper:** [Generative Iris Prior Embedded Transformer for Iris Restoration](https://arxiv.org/pdf/2407.00261v2)

**Question:** What recognition accuracy was reached on iris photos taken with smartphone cameras?

**Answer:** not answered in the paper

### q024 (problem) - approved

**Paper:** [Geometric Algebra Transformer](https://arxiv.org/pdf/2305.18415v3)

**Question:** What was missing from existing neural network designs for geometric data?

**Answer:** A single architecture that works across many geometric types while respecting their symmetries.

- [Page 1](https://arxiv.org/pdf/2305.18415v3#page=1): "there is no single architecture that can be applied to such a wide variety of geometric types while respecting their symmetries."

### q025 (results) - approved

**Paper:** [Geometric Algebra Transformer](https://arxiv.org/pdf/2305.18415v3)

**Question:** In the block-stacking task, how little training data was enough to match rival models trained on everything?

**Answer:** 1% of the trajectories.

- [Page 9](https://arxiv.org/pdf/2305.18415v3#page=9): "matching the performance of a Diffuser model or Transformer trained on the full dataset even when training only on 1% of the trajectories. 4.4 Scaling Finally, we study GATr’s computational"

### q026 (problem) - approved

**Paper:** [Faster Depth-Adaptive Transformers](https://arxiv.org/pdf/2004.13542v4)

**Question:** Why can a unit that decides when to stop processing a word give unreliable results?

**Answer:** It gets no direct supervision for choosing depth, so it may be under-optimised and inaccurate.

- [Page 1](https://arxiv.org/pdf/2004.13542v4#page=1): "there is no speciﬁc supervision of depth se- lection, the halting unit may be under-optimized and inaccu- rate, which results in suboptimal and unstable performance"

- [Page 1](https://arxiv.org/pdf/2004.13542v4#page=1): "there is no explicit supervision to directly train the halting unit of"

### q027 (unanswerable) - approved

**Paper:** [Faster Depth-Adaptive Transformers](https://arxiv.org/pdf/2004.13542v4)

**Question:** What BLEU score did the depth-adaptive model get on English-German translation?

**Answer:** not answered in the paper

### q028 (method) - approved

**Paper:** [STream3R: Scalable Sequential 3D Reconstruction with Causal Transformer](https://arxiv.org/pdf/2508.10893v1)

**Question:** How does the model reuse what it learned from earlier frames when a new frame arrives?

**Answer:** It caches features of past frames and attends to them with causal attention (like a KV cache).

- [Page 1](https://arxiv.org/pdf/2508.10893v1#page=1): "Features from previously observed frames are cached as context for future inference."

- [Page 2](https://arxiv.org/pdf/2508.10893v1#page=2): "the tokens of processed observations will be saved as reference for registering incoming"

- [Page 4](https://arxiv.org/pdf/2508.10893v1#page=4): "caches the features from the past frames as context and sequentially processes the incoming frame by performing causal attention over the accumulated"

- [Page 4](https://arxiv.org/pdf/2508.10893v1#page=4): "applies causal attention to the memory tokens cached from previous observations."

- [Page 9](https://arxiv.org/pdf/2508.10893v1#page=9): "directly attends to cached features of existing observations."

### q029 (unanswerable) - approved

**Paper:** [STream3R: Scalable Sequential 3D Reconstruction with Causal Transformer](https://arxiv.org/pdf/2508.10893v1)

**Question:** How much electricity did training the reconstruction model use?

**Answer:** not answered in the paper

### q030 (results) - approved

**Paper:** [Thermodynamic Isomorphism of Transformers: A Lagrangian Approach to Attention Dynamics](https://arxiv.org/pdf/2602.08216v2)

**Question:** Which comes first during training: the peak in the specific-heat measure or the start of generalisation?

**Answer:** The peak comes first.

- [Page 1](https://arxiv.org/pdf/2602.08216v2#page=1): "we observe a robust peak in this fluctuation measure that consistently precedes the onset"

- [Page 10](https://arxiv.org/pdf/2602.08216v2#page=10): "consistently preceding the grokking transition, the peak magnitude did not exhibit asymptotic power-law divergence"

- [Page 10](https://arxiv.org/pdf/2602.08216v2#page=10): "its peak consistently precedes the grokking transition in modular arithmetic tasks."

### q031 (unanswerable) - approved

**Paper:** [Thermodynamic Isomorphism of Transformers: A Lagrangian Approach to Attention Dynamics](https://arxiv.org/pdf/2602.08216v2)

**Question:** What specific-heat peak was measured for GPT-2?

**Answer:** not answered in the paper

### q032 (method) - approved

**Paper:** [Stratified Transformer for 3D Point Cloud Segmentation](https://arxiv.org/pdf/2203.14508v1)

**Question:** How are the keys chosen for each query point?

**Answer:** Nearby points are sampled densely and distant points sparsely (stratified sampling).

- [Page 1](https://arxiv.org/pdf/2203.14508v1#page=1): "we sample nearby points densely and distant points sparsely as its keys in a"

- [Page 2](https://arxiv.org/pdf/2203.14508v1#page=2): "both denser nearby points and sparser distant points are sampled to form the keys all together,"

### q033 (table) - approved

**Paper:** [Stratified Transformer for 3D Point Cloud Segmentation](https://arxiv.org/pdf/2203.14508v1)

**Question:** What mIoU did max pooling and KPConv each give as the first-layer embedding on S3DIS?

**Answer:** Max pooling 70.3 and KPConv 72.0.

- [Page 7](https://arxiv.org/pdf/2203.14508v1#page=7): "Method Linear PointTrans block Max pool Avg pool KPConv mIoU 68.9 69.7 70.3 71.0 72.0 ∆"

### q034 (table) - approved

**Paper:** [Retinex-guided Histogram Transformer for Mask-free Shadow Removal](https://arxiv.org/pdf/2504.14092v1)

**Question:** How many parameters and FLOPs does the proposed shadow removal model need?

**Answer:** 17.5M parameters and 66.4G FLOPs.

- [Page 6](https://arxiv.org/pdf/2504.14092v1#page=6): "IFBlend [44] 271.9 103.8 ReHiT (Ours) 17.5 66.4 Table 2. Model complexity comparison"

### q035 (unanswerable) - approved

**Paper:** [Retinex-guided Histogram Transformer for Mask-free Shadow Removal](https://arxiv.org/pdf/2504.14092v1)

**Question:** How many people took part in the user study of shadow removal quality?

**Answer:** not answered in the paper

## Last 15 questions

### q036 (problem, dev) - approved

**Paper:** [A Latent Transformer for Disentangled Face Editing in Images and Videos](https://arxiv.org/pdf/2106.11895v2)

**Question:** What weakness did most earlier work on changing facial features have when it came to image size?

**Answer:** It mostly handled low-resolution images, and left visible artifacts on high-resolution ones.

- [Page 2](https://arxiv.org/pdf/2106.11895v2#page=2): "Previous works regarding fa- cial attributes are extensive and mainly focus on images of limited resolution."
- [Page 1](https://arxiv.org/pdf/2106.11895v2#page=1): "these approaches are lim- ited in resolution and generate noticeable artifacts on high resolution images."

### q037 (method, dev) - approved

**Paper:** [A Latent Transformer for Disentangled Face Editing in Images and Videos](https://arxiv.org/pdf/2106.11895v2)

**Question:** How many editing networks are trained if you want to control several facial features?

**Answer:** One separate latent transformer for each attribute.

- [Page 5](https://arxiv.org/pdf/2106.11895v2#page=5): "We train a separate latent trans- former for each facial attribute."
- [Page 3](https://arxiv.org/pdf/2106.11895v2#page=3): "For each attribute ak, a different Tk is trained."

### q038 (results, dev) - approved

**Paper:** [A Spark of Vision-Language Intelligence: 2-Dimensional Autoregressive Transformer for Efficient Finegrained Image Generation](https://arxiv.org/pdf/2410.01912v1)

**Question:** Did using more codes per image position make the generated ImageNet pictures better?

**Answer:** No. Training loss went down, but greater depth did not improve ImageNet image quality.

- [Page 10](https://arxiv.org/pdf/2410.01912v1#page=10): "increased depth doesn’t improve ImageNet generation fidelity, possibly due to the larger sampling space."

### q039 (unanswerable, dev) - approved

**Paper:** [DnSwin: Toward Real-World Denoising via Continuous Wavelet Sliding-Transformer](https://arxiv.org/pdf/2207.13861v2)

**Question:** How well does the denoiser work on medical scans such as CT or MRI?

**Answer:** not answered in the paper

### q040 (problem, test) - approved

**Paper:** [Retinex-guided Histogram Transformer for Mask-free Shadow Removal](https://arxiv.org/pdf/2504.14092v1)

**Question:** What extra input do many shadow removal methods depend on, and why is that a drawback?

**Answer:** Shadow masks, which are hard to obtain, so the methods generalise poorly to real scenes.

- [Page 1](https://arxiv.org/pdf/2504.14092v1#page=1): "many existing approaches rely on shadow masks that are difficult to obtain, limit- ing their generalization to real-world scenes."
- [Page 2](https://arxiv.org/pdf/2504.14092v1#page=2): "these methods face challenges in acquiring accurate shadow masks, especially in complex real-world scenes where man- ual annotations or automatic predictions may be unreliable."

### q041 (problem, test) - approved

**Paper:** [STream3R: Scalable Sequential 3D Reconstruction with Causal Transformer](https://arxiv.org/pdf/2508.10893v1)

**Question:** What held back earlier methods that rebuild 3D scenes from many images?

**Answer:** They needed expensive global optimization or used simple memory that scales poorly with longer sequences.

- [Page 1](https://arxiv.org/pdf/2508.10893v1#page=1): "multi-view reconstruction either depend on expensive global optimization or rely on simplistic memory mechanisms that scale poorly with sequence length."

### q042 (method, test) - approved

**Paper:** [BloomNet: A Robust Transformer based model for Bloom's Learning Outcome Classification](https://arxiv.org/pdf/2108.07249v1)

**Question:** Which two kinds of language information does the model take from separately trained models?

**Answer:** Part-of-speech (POS) and named entity recognition (NER) information.

- [Page 3](https://arxiv.org/pdf/2108.07249v1#page=3): "We use POS (Part-Of-Speech) and NER (Named Entity Recognition) information coming from a trained model for POS and NER tasks respectively."

### q043 (method, test) - approved

**Paper:** [Generative Iris Prior Embedded Transformer for Iris Restoration](https://arxiv.org/pdf/2407.00261v2)

**Question:** Where does the restoration model get its knowledge of what iris texture looks like?

**Answer:** From a GAN pre-trained on irises, added through an iris feature modulator.

- [Page 1](https://arxiv.org/pdf/2407.00261v2#page=1): "we pretrain an iris generative adversarial net- work (GAN) to obtain the rich iris prior, and incorporate it into the iris restoration process with our iris feature modulator."
- [Page 1](https://arxiv.org/pdf/2407.00261v2#page=1): "We pretrain an iris GAN as a generative iris prior and incorporate features of multi-resolution images using our iris feature modulator."

### q044 (method, test) - approved

**Paper:** [Spike-driven Transformer V2: Meta Spiking Neural Network Architecture Inspiring the Design of Next-generation Neuromorphic Chips](https://arxiv.org/pdf/2404.03663v1)

**Question:** Which kind of residual connection does the spiking network use, and what does it link?

**Answer:** The membrane shortcut (MS), which links the membrane potentials of neurons.

- [Page 6](https://arxiv.org/pdf/2404.03663v1#page=6): "Membrane Shortcut (MS) makes a shortcut between the membrane potential of neurons, and can achieve identity mapping with spike-driven (Hu et al., 2024). We use MS in this work"

### q045 (results, test) - approved

**Paper:** [Glance-and-Gaze Vision Transformer](https://arxiv.org/pdf/2106.02277v1)

**Question:** What segmentation score does the tiny model get on ADE20K when tested at a single scale?

**Answer:** 46.4% mIoU.

- [Page 7](https://arxiv.org/pdf/2106.02277v1#page=7): "GG-T achieves 46.4% mIoU with single-scale testing, which surpasses ResNet50, PVT-Small, Swin- T’s multi-scale testing results"

### q046 (results, test) - approved

**Paper:** [Faster Depth-Adaptive Transformers](https://arxiv.org/pdf/2004.13542v4)

**Question:** At best, how much faster than the original Transformer do the two proposed approaches run?

**Answer:** Up to about 7 times faster.

- [Page 1](https://arxiv.org/pdf/2004.13542v4#page=1): "our approaches can speed up the vanilla Transformer (up to 7x) while pre- serving high accuracy."
- [Page 2](https://arxiv.org/pdf/2004.13542v4#page=2): "our proposed approaches can accelerate the vanilla Transformer up to 7x, while pre- serving high accuracy."
- [Page 2](https://arxiv.org/pdf/2004.13542v4#page=2): "Both of our approaches can accelerate the vanilla Trans- former up to 7x, while preserving high accuracy."
- [Page 7](https://arxiv.org/pdf/2004.13542v4#page=7): "both of our approaches run about 7x faster than the ﬁxed-layer baseline"
- [Page 7](https://arxiv.org/pdf/2004.13542v4#page=7): "our approaches can speed up the vanilla Trans- former (up to 7x) while preserving high accuracy."

### q047 (results, test) - approved

**Paper:** [ResT: An Efficient Transformer for Visual Recognition](https://arxiv.org/pdf/2105.13677v5)

**Question:** How does the accuracy of the biggest ResT model compare with Swin-S?

**Answer:** It is 0.3 percentage points higher (83.6% vs 83.3%).

- [Page 7](https://arxiv.org/pdf/2105.13677v5#page=7): "+0.3% for ResT-Large (83.6%) over Swin-S(83.3%) using 224 × 224 input."

### q048 (dataset, test) - approved

**Paper:** [Geometric Algebra Transformer](https://arxiv.org/pdf/2305.18415v3)

**Question:** How many artery meshes were used for training, and roughly how many nodes does each have?

**Answer:** 1600 training meshes with about 7000 nodes each.

- [Page 8](https://arxiv.org/pdf/2305.18415v3#page=8): "meshes are large (around 7000 nodes in our data) and datasets typically small (we work with 1600 training meshes)."
- [Page 22](https://arxiv.org/pdf/2305.18415v3#page=22): "It consists of 2000 meshes of human arteries, of which 1600 are used for training the remaining for validation and evaluation. Each mesh has around 7000 nodes."

### q049 (unanswerable, test) - approved

**Paper:** [Stratified Transformer for 3D Point Cloud Segmentation](https://arxiv.org/pdf/2203.14508v1)

**Question:** What segmentation accuracy was reached on outdoor LiDAR scans from self-driving cars?

**Answer:** not answered in the paper

### q050 (unanswerable, test) - approved

**Paper:** [MST++: Multi-stage Spectral-wise Transformer for Efficient Spectral Reconstruction](https://arxiv.org/pdf/2204.07908v1)

**Question:** How accurate is the reconstruction on pictures taken by satellites?

**Answer:** not answered in the paper
