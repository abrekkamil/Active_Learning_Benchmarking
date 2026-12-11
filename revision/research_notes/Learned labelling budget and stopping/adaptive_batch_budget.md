# Adaptive or learned batch sizes and budget allocation across rounds in active learning

Notes written 11 Dec 2026 for a novelty check. The planned method is a learned controller. It sets how many samples to label in each round and when to stop. It is trained by policy gradient over simulated episodes, with annotation cost in the reward, for deep semantic segmentation of cracks.

Reading status is marked on every item. "Abstract read" means I read the abstract or a page that gives it. "Text read" means I read part of the full text. "Search snippet only" means I saw only a search-engine summary, which can be wrong. "Not read" means I know of the paper but did not check it in this session.

## Q1. Methods that vary the per-round batch size

### Takeaway
Adaptive batch size methods exist, but the ones I could verify are analytic or optimisation-based, and none is for deep segmentation. AdaBatAL (Adachi et al., AISTATS 2024) sets the batch size from a quadrature precision rule on Gaussian processes, and Chakraborty et al. (2011, 2015) set it inside one optimisation with the selection. The only learned (RL) batch-size controller I found is an OpenReview submission, "ABAS-RAL", which I could not open; it is the closest prior art and must be checked by hand.

### Cited Findings
- **AdaBatAL (Adachi et al., AISTATS 2024, PMLR 238:496–504).** Treats batch selection as a quadrature problem. It fixes a precision requirement, and the batch size and locations then adapt. It avoids a brute-force search over batch sizes. It extends to constrained AL and optimisation. Text read. — [PMLR](https://proceedings.mlr.press/v238/adachi24b.html); [arXiv 2306.05843](https://arxiv.org/html/2306.05843v2)
  - Mechanism: a linear program with tolerance ε_LP; batch size = number of non-zero weights, capped by an upper bound n. Larger ε_LP gives smaller batches; as ε_LP → ∞ the batch size → 1. Analytic, not learned. — [arXiv 2306.05843](https://arxiv.org/html/2306.05843v2)
  - In batch BO on Hartmann the batch size fell over iterations for every tolerance; the authors read this as exploration then exploitation. — [arXiv 2306.05843](https://arxiv.org/html/2306.05843v2)
  - Models: fully Bayesian GP (AL) and standard GP (BO). Synthetic functions and real tasks (Electrolyte, Cantilever, Steel, PestControl, Malaria, etc.). No deep learning in experiments. No segmentation. — [arXiv 2306.05843](https://arxiv.org/html/2306.05843v2)
  - The authors say that, to their knowledge, adaptive batch size had been studied only in BO; their one adaptive baseline is Nguyen et al. 2016, "Budgeted batch Bayesian optimization" (B3O). — [arXiv 2306.05843](https://arxiv.org/html/2306.05843v2)
- **Chakraborty, Balasubramanian, Panchanathan: dynamic / adaptive batch mode AL.** CVPR 2011 ("An optimization based framework for dynamic batch mode active learning") and AAAI 2011 ("Dynamic batch mode active learning via L1 regularization") put the batch size and the selection criteria into a single formulation. Abstract-level pages read. — [ASU CVPR 2011 page](https://cubic.asu.edu/node/240); [AAAI 2011](https://ojs.aaai.org/index.php/AAAI/article/view/8042)
  - TNNLS 2015 "Adaptive Batch Mode Active Learning" is listed, but the page has no abstract; its method is **not read**. — [ASU TNNLS page](https://cubic.asu.edu/index.php/node/302)
  - The CVPR 2011 PDF's citation keys point to biometrics/face data (FacePix, MOBIO) and to Hoi 2006 and Guo 2008 batch mode AL. I could not extract the body text, so the model type is **not read** (inferred: shallow learners, not deep). — [CVPR 2011 PDF](https://cubic.asu.edu/sites/default/files/2019-03/Charaborty2011CVPR.pdf)
  - A third party (CLAMShell) describes it as setting batch size dynamically, but says it is not generic across learners and needs the labelling time per instance. Secondary source. — [CLAMShell arXiv 1509.05969](https://arxiv.org/pdf/1509.05969)
- **"ABAS-RAL: Adaptive BAtch Size using Reinforced Active Learning" (OpenReview, id pRUxNDrfvk).** Search snippet only: it frames annotation as an MDP and uses RL to choose batch sizes, with two policies (one for precision and budget, one to adapt the batch size to learning progress), and reports lower annotation cost than fixed-batch AL. The OpenReview page and API were blocked by a bot check, so authors, year, venue status, tasks, model type and reward are **unknown**. — [OpenReview pRUxNDrfvk](https://openreview.net/forum?id=pRUxNDrfvk)
- **Soft Strategy Selection / FractAL (Gupta and Lopez, arXiv 2610.05544, 4 Oct 2026).** Splits each round's batch across a portfolio of strategies. The total batch B is **fixed**; only the split changes. The split is updated by online mirror descent (exponentiated gradient) on influence-function rewards, with an exploration floor. Analytic update, not RL. Tasks: CIFAR-10 classification, regression, and genetic perturbation; no segmentation. It cites no work on varying batch size across rounds. Text read (first 100k characters). — [arXiv 2610.05544](https://arxiv.org/html/2610.05544)
- **Stochastic Batch Acquisition (Kirsch et al., TMLR 2023).** Fixed acquisition sizes with ablations. They write that "the acquisition size could be adapted dynamically, with larger batch sizes acceptable in later acquisition steps", and "We leave the exploration of this for future work." BatchBALD does better with smaller acquisition sizes; BADGE can do better with larger ones. Deep classification (Repeated-MNIST, EMNIST). Text read. — [arXiv 2106.12059](https://arxiv.org/html/2106.12059)
- **Dynamic query scheduler (van der Veen et al., Sci Rep 2023, 13:15478).** Varies *when* to query (training epochs between queries), not how many: one sample per query. Rule-based: query when the 5-epoch moving training loss < 1e-4, or after ≥ 20 epochs if the loss plateaus. Deep (ResNet18), binary classification of cardiac MRI slices, not segmentation. Text read. — [PMC10509220](https://pmc.ncbi.nlm.nih.gov/articles/PMC10509220/)
- **Ready Policy One (Ball et al., 2020).** Model-based RL, not labelling. An early-stopping rule on a residual decides when to stop collecting data in a batch (cap 3,000), so the effective batch size adapts. Rule-based. Search snippet only. — [arXiv 2002.02693](https://arxiv.org/pdf/2002.02693)
- **Diffusion-based deep AL (arXiv 2003.10339).** Splits each batch into smaller mini-batch queries because large batches over-sample some regions. Search snippet only. — [arXiv 2003.10339](https://arxiv.org/pdf/2003.10339)
- **Batch Active Learning at Scale (Citovsky et al., NeurIPS 2021).** Cluster-Margin scales to batches of 100K–1M. Batch size is fixed per run. Search snippet only. — [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/file/64254db8396e404d9223914a0bd355d2-Paper.pdf)
- **Human-in-the-loop relation extraction (Welch et al., HumL@WWW 2018).** Varied the initial batch with later batches fixed at 5; slides report an initial batch of about 30 worked best and fewer than 20 overfit; larger batches hurt. Text task, shallow. Search snippet only. — [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3184558.3191546); [slides](https://humlworkshop.github.io/HumL-WWW2018/slides/welch_HumL2018.pdf)

### Inferences
- Verified adaptive-batch methods split into: analytic precision rules on GPs (AdaBatAL, B3O in BO), joint optimisation in shallow batch-mode AL (Chakraborty), and rule-based schedulers (van der Veen; Ready Policy One). None of the ones I read is learned by RL, deep segmentation, or crack-specific.
- AdaBatAL and Kirsch point in opposite directions (AdaBatAL batches shrink in BO; Kirsch suggests larger batches later in deep AL). This disagreement is itself a reason a learned controller could be useful, but that is my inference.
- If ABAS-RAL is what the snippet says, it overlaps with "RL chooses batch size with cost in the objective". The planned method would then need to differ on segmentation, stopping, policy-gradient training over simulated episodes, or the crack/cost setting.

### Gaps
- ABAS-RAL: authors, year, whether accepted, tasks (classification or segmentation?), deep or not, whether it stops, reward form. OpenReview blocked automated access. **Highest priority to check by hand.**
- Chakraborty TNNLS 2015 method and model; Hoi et al. 2006 and Guo 2010 batch mode AL (I believe these use a fixed, given batch size, but **not read**).
- Nguyen et al. 2016 B3O mechanism (only named by Adachi).

## Q2. Budget allocation across rounds, number of rounds, and cold-start size

### Takeaway
Deep AL benchmarks study starting budget and query size as fixed settings, not as a schedule. Lüth et al. (NeurIPS 2023) show query size matters for some methods (BALD) and say the interaction is an open question; Hacohen et al. (ICML 2022) show the best strategy flips with total budget. I found no paper that learns or optimises how to split a fixed budget across rounds for deep segmentation.

### Cited Findings
- **Lüth et al., "Navigating the Pitfalls of Active Learning Evaluation" (NeurIPS 2023, arXiv 2301.10625).** Text read.
  - Starting budget (P2): three regimes per dataset, 5×C, 25×C, 100×C labels (CIFAR-100: 5×C, 10×C, 50×C); e.g. CIFAR-10 50/250/1000, ISIC-2019 40/200/800. "AL methods are more robust with regard to small starting budgets than previously reported." Except Entropy, no cold-start problem for any query method (some exceptions with self-SL). — [ar5iv 2301.10625](https://ar5iv.labs.arxiv.org/html/2301.10625)
  - Query size (P3): set equal to the starting budget per regime; ablation on CIFAR-100 (50/500/2000) and ISIC-2019 (10/40/160). "Small query sizes represent an effective countermeasure against the cold-start problem for BALD"; no considerable effect for other methods; BADGE reliable at all sizes. "The exact interaction between query size and performance remains an open research question." — [ar5iv 2301.10625](https://ar5iv.labs.arxiv.org/html/2301.10625)
  - Query size is fixed within each run; no schedule across rounds. Image classification only. — [ar5iv 2301.10625](https://ar5iv.labs.arxiv.org/html/2301.10625)
  - It argues query size must be chosen beforehand because it cannot be validated on the task (the "validation paradox"). Search snippet. — [arXiv 2301.10625](https://arxiv.org/abs/2301.10625)
- **Hacohen, Dekel, Weinshall, "Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets" (ICML 2022).** Typical examples are best at low budget, atypical at high budget (a phase transition). TypiClust for low budgets; 10 labels on CIFAR-10 with semi-supervised training reach 93.2 %, +39.4 % over random. Classification. Abstract read via search. — [PMLR v162](https://proceedings.mlr.press/v162/hacohen22a.html); [arXiv 2202.02794](https://arxiv.org/pdf/2202.02794)
- **Chen et al., "Making Your First Choice: To Address Cold Start Problem in Vision Active Learning" (arXiv 2210.02442).** Frames cold start as a biased, outlier initial query and proposes how to choose it; CIFAR-10-LT and three medical imaging datasets. The abstract gives no rule for how many to label initially. Abstract read. — [arXiv 2210.02442](https://arxiv.org/abs/2210.02442)
- **Munjal et al., "Towards Robust and Reproducible Active Learning Using Neural Networks" (CVPR 2022, arXiv 2002.09564).** Recommends repeating experiments under varied settings including budget size. Its batch-size findings are **not read**. — [arXiv 2002.09564](https://arxiv.org/pdf/2002.09564)
- **Beck et al., "Effective Evaluation of Deep Active Learning on Image Classification Tasks" (arXiv 2106.15324).** Known to study batch size; findings **not read**. — [arXiv 2106.15324](https://arxiv.org/abs/2106.15324)
- **Ji et al., "Randomness Is the Root of All Evil" (WACV 2023).** Evaluation reliability; batch-size content **not read**. — [CVF](https://openaccess.thecvf.com/content/WACV2023/papers/Ji_Randomness_Is_the_Root_of_All_Evil_More_Reliable_Evaluation_WACV_2023_paper.pdf)
- **dynamicAL (Wang et al., NeurIPS 2022).** "Given the total label budget B, the increasing of query size always leads to the decreasing of query round"; more rounds can help. Search snippet only. — [arXiv 2110.08611](https://arxiv.org/pdf/2110.08611)
- **Bayesian AL for production (Atighehchian et al., 2020).** On CIFAR-10, BALD is weaker with large query sizes, so Entropy becomes competitive; larger query sizes proposed for efficiency. Search snippet only. — [arXiv 2006.09916](https://arxiv.org/pdf/2006.09916)
- **Predictive Accuracy-Based AL for medical segmentation (IJCAI 2024).** Per-round batch b = total budget / preset maximum iterations, i.e. an even split. Search snippet only. — [arXiv 2405.00452](https://arxiv.org/html/2405.00452v1)
- **nnActive (arXiv 2511.19183, 3D biomedical segmentation).** Low, medium, high label regimes over five AL loops; starting budget and query size each 20 % of the regime's total budget (fixed, even). Search snippet only. — [arXiv 2511.19183](https://arxiv.org/pdf/2511.19183)
- **Active in-context learning for tabular foundation models (arXiv 2603.27385).** Tested batch sizes 5–20 as a trade-off between update frequency and within-batch diversity; notes little gain in the cold-start regime. Search snippet only. — [arXiv 2603.27385](https://arxiv.org/html/2603.27385)

### Inferences
- In deep AL the standard is a fixed starting budget plus a fixed query size per round. Even segmentation benchmarks (nnActive, the IJCAI 2024 method) use an even split. So "how to spend a fixed budget across rounds" is treated as a hyperparameter, not a decision.
- Lüth's "validation paradox" is an argument for a controller trained on *other* (simulated) tasks, as the planned method does. That is my inference, not a claim in the paper.

### Gaps
- Beck et al. 2021, Munjal et al. 2022 and Ji et al. 2023: their batch-size results were not read.
- I found no study that compares growing vs shrinking per-round batches under a fixed total budget for deep networks, and none for segmentation.
- I did not find a paper that gives a rule for "how much to label initially" for deep segmentation; Lüth gives classification regimes only.

## Q3. Per-round budget or stopping as an MDP / RL action (incl. segmentation, medical, cracks)

### Takeaway
RL-based AL is common, but in almost every paper I found the RL action is *which* samples or regions to label, with a fixed batch per step and a fixed total budget. Stopping is mostly rule-based. Only the unverified ABAS-RAL snippet describes RL choosing the batch size, and Konyushkova et al. put a per-iteration penalty in the reward. I found no paper that learns per-round batch size or stopping for segmentation, medical imaging or crack inspection.

### Cited Findings
- **ABAS-RAL (OpenReview pRUxNDrfvk).** RL chooses batch sizes in an MDP; cost-reduction claim. Search snippet only (see Q1). — [OpenReview](https://openreview.net/forum?id=pRUxNDrfvk)
- **Reinforced Active Learning for Image Segmentation (Casanova et al., ICLR 2020, arXiv 2002.06583).** Learns a region-selection policy with an adapted batch-mode DQN that labels several regions per step. Batch size fixed; selection is learned, not the budget. Deep semantic segmentation. Search snippet only. — [arXiv 2002.06583](https://arxiv.org/pdf/2002.06583)
- **RLDAL (Expert Systems with Applications, 2026).** RL-driven AL for region-level medical image segmentation; reports up to 98 % of fully supervised performance with a small fraction of the budget. Whether it adapts batch size is **unknown** (abstract snippet only). — [ScienceDirect S0957417426035712](https://www.sciencedirect.com/science/article/abs/pii/S0957417426035712)
- **MiSiCAL, "Mining of Single-Class by Active Learning for Semantic Segmentation" (arXiv 2307.09109).** Builds the AL policy with deep RL, targeting a class. Training stops by a fixed rule (mIoU not improving for 5 epochs); no learned stopping. Search snippet only. — [arXiv 2307.09109](https://arxiv.org/pdf/2307.09109)
- **BALQ, "Learning Generalizable Batch Active Learning Strategies via Deep Q-networks" (AAAI 2023).** Batch size k set in advance; at most B samples in total; finite-horizon MDP. Search snippet only. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/26989/26761)
- **Fang et al., "Learning how to Active Learn: A Deep RL Approach" (EMNLP 2017).** Stream-based, per-instance select-or-not action; the fixed total budget is the terminal state. Search snippet only. — [arXiv 1708.02383](https://arxiv.org/pdf/1708.02383)
- **Konyushkova et al., "Discovering General-Purpose Active Learning Strategies" (arXiv 1810.04114).** Reward penalises each iteration until a target quality is reached, so fewer iterations give a larger return. This ties the policy to annotation cost, but the action is which sample, not how many. Search snippet only. — [arXiv 1810.04114](https://arxiv.org/pdf/1810.04114)
- **Learning active learning in the batch-mode setup (OpenReview PDF).** MDP in which a step adds one sample to a batch; batch-size handling unclear. Search snippet only. — [OpenReview PDF](https://openreview.net/pdf/3524e90f8500b156626d85f70065c261f5b645d6.pdf)
- **Padmakumar et al., "Learning a Policy for Opportunistic Active Learning" (EMNLP 2018).** Learned policy in dialog; batches are dialogs. Search snippet only. — [arXiv 1808.10009](https://arxiv.org/html/1808.10009)
- **Stopping rules in segmentation (rule-based).**
  - PDSC (SPIE Medical Imaging 2026): a dynamic stopping criterion for medical segmentation that fits a Chebyshev polynomial to validation loss and watches its smoothed gradient; 3D U-Net on three Medical Segmentation Decathlon tasks. Search snippet only. — [SPIE](https://spie.org/medical-imaging/presentation/PDSC--a-dynamic-stopping-criterion-for-active-learning-in/13925-57)
  - Suggestive segmentation of biomedical stacks: stop at a target Dice or a maximum annotation effort. Search snippet only. — [PMC11605667](https://pmc.ncbi.nlm.nih.gov/articles/PMC11605667/)
  - Stopping by error stability (Ishibashi and Hino; analytic). Search snippet only. — [arXiv 2104.01836](https://arxiv.org/pdf/2104.01836)
  - A survey of deep AL says most methods use predefined stopping rules. Search snippet only. — [arXiv 2009.00236](https://arxiv.org/pdf/2009.00236)

### Inferences
- Learned *selection* for segmentation (Casanova 2020, MiSiCAL, RLDAL) is established prior art, so the novelty cannot rest on "RL in AL for segmentation".
- Learned *batch size per round* plus *learned stopping* with annotation cost in the reward, for deep segmentation, appears unclaimed in what I could verify. The open risk is ABAS-RAL (and possibly RLDAL's full text).
- Summary table (my classification from the items above):

| work | varies per-round size? | how | deep? | segmentation? | read |
|---|---|---|---|---|---|
| AdaBatAL (Adachi 2024) | yes | analytic (quadrature LP) | no (GP) | no | text |
| B3O (Nguyen 2016) | yes (BO) | not read | no (GP, inferred) | no | named only |
| Chakraborty 2011/2015 | yes | joint optimisation (L1) | no (inferred) | no (biometrics) | abstract pages |
| ABAS-RAL (OpenReview) | yes | RL (snippet) | unknown | unknown | snippet |
| FractAL (Gupta & Lopez 2026) | no (split across strategies) | mirror descent | partly | no | text |
| van der Veen 2023 | timing only | rule | yes | no | text |
| Kirsch 2023 | no (suggests it) | — | yes | no | text |
| Lüth 2023, nnActive 2025, IJCAI 2024 | no (fixed/even) | — | yes | nnActive, IJCAI yes | text / snippet |
| Casanova 2020, MiSiCAL, RLDAL, BALQ | no (fixed per step) | RL selects samples | yes | yes (not BALQ) | snippet |
| Konyushkova 2019 | no | RL; per-iteration penalty | partly | no | snippet |
| PDSC 2026 | stopping only | rule | yes | yes (medical) | snippet |

### Gaps
- No crack or infrastructure-inspection paper on adaptive per-round budget or learned stopping turned up in these searches; I did not run a crack-specific search, so this is absence of evidence only.
- RLDAL's full text (paywall) and ABAS-RAL (bot check) were not read; both should be checked before claiming novelty.
- I did not search Semantic Scholar or MICCAI proceedings directly for "budget-aware" or "dynamic budget" segmentation AL; a citation search forward from Adachi 2024 and Lüth 2023 is the next step.
