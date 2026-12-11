# Stopping criteria for active learning: fixed, learned and cost-based rules (searched 11 Dec 2026)

Scope: novelty check for a planned learned controller that sets the per-round labelling budget AND decides when to stop, with annotation cost in the reward, for deep crack segmentation.
Reading level is marked on each line: "[abstract]" = abstract or landing page read; "[text]" = part of the full text read; "[snippet]" = only a search-result summary seen, not the paper itself. Search budget: about 30 searches and fetches. Not a full systematic review.

## Key question 1: Classic and recent fixed stopping rules (AL and technology-assisted review)

### Takeaway
Almost all stopping work is a fixed, hand-made rule with a threshold. It looks at confidence, at prediction stability on an unlabelled "stop set", or at the slope of a learning curve. A few rules are framed by cost: Dimitrakakis & Savu-Krohn 2008, Ishibashi & Hino 2021, and the Pullar-Strecker et al. 2024 cost measure. These rules were tested on classic classifiers (SVM, random forest, logistic regression, one small neural net), mostly for text. TAR has its own rules (knee, target, statistical tests) that aim for a recall target with as little review effort as possible.

### Cited Findings
**Classic AL stopping rules (mostly NLP, 2007–2010)**
- Pullar-Strecker et al. list 13 published criteria [text]:
  - Max-confidence (Zhu & Hovy 2007).
  - Entropy-MCS, MES and OracleAcc-MCS (Zhu et al. 2008a).
  - Classification change and Overall uncertainty (Zhu et al. 2008b).
  - Performance convergence and Uncertainty convergence (Laws & Schütze 2008).
  - Contradictory information (Vlachos 2008).
  - Stabilizing predictions (Bloodgood & Vijay-Shanker 2009).
  - VM and EVM (Ghayoomi 2010).
  - SSNCut (Fu & Yang 2015).

  — [Pullar-Strecker et al., arXiv 2110.03802 (HTML v1)](https://arxiv.org/html/2110.03802v1)
- Vlachos: his rule needs a consistent drop in the classifier's confidence before it stops [snippet]. — [Vlachos, Computer Speech & Language (preprint PDF)](https://www.cl.cam.ac.uk/~av308/vlachos_active_csl07.pdf); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S088523080700068X)
- Laws & Schütze 2008 (named-entity recognition): estimate the gradient of the learning curve and stop when it nears 0 [snippet]. — [ACL Anthology C08-1059](https://aclanthology.org/C08-1059.pdf)
- Zhu et al. 2008 have a multi-criteria rule to stop AL [snippet]. — [ACL Anthology C08-1142](https://aclanthology.org/C08-1142.pdf)
- Bloodgood & Vijay-Shanker 2009, Stabilizing Predictions (SP) [snippet]:
  - SP compares the predictions of models trained one after another on an unlabelled stop set.
  - It stops when their agreement (Kappa) is high enough.
  - The paper also argues that users need to be able to adjust when it stops.

  — [Bloodgood & Vijay-Shanker, arXiv 1409.5165 (ar5iv)](https://ar5iv.arxiv.org/html/1409.5165)
- Bloodgood & Grothendieck: if the Kappa agreement between two models is above T, their F-measures differ by at most 4(1−T)/T [snippet]. — [via search on arXiv 1504.06329](https://arxiv.org/abs/1504.06329)
- Altschuler & Bloodgood 2019 propose "Predicted Change of F Measure". It estimates how much the model's performance is changing at each iteration, without labelled data [snippet]. — [arXiv 1901.09118](https://arxiv.org/pdf/1901.09118)
- Beatty, Kochis & Bloodgood 2019 compare unlabelled data with labelled data for stopping AL in text classification. I found the title only and did not read the paper. — [arXiv 1901.09126](https://arxiv.org/abs/1901.09126v2)
- Kurlandski & Bloodgood 2022 (IEEE ICSC) [abstract]:
  - The choice of stop set changes the results of both stability-based and confidence-based stopping a lot.
  - Unbiased, representative stop sets work better than the biased ones used in some recent work.
  - With good stop sets, Stabilizing Predictions beats confidence-based stopping.

  — [arXiv 2201.05460](https://arxiv.org/abs/2201.05460v2)
- A 2017 ACM paper ("Stopping criterion for active learning with model stability") stops when no remaining unlabelled example would change the model by more than a threshold. It was tested on logistic regression and SVMs [snippet]. — [ACM 10.1145/3125645](https://dl.acm.org/doi/10.1145/3125645)

**Cost-based and decision-theoretic rules**
- Dimitrakakis & Savu-Krohn 2008 (FoIKS; arXiv 2007 title "Optimal stopping rules for active learning") [abstract]:
  - The objective is a cost that combines expected model performance with the total cost of the labels used.
  - They use it to decide when to stop and to compare methods.
  - Their stopping times come close to the optimal ones.
  - This is the "OBSV" rule.

  — [arXiv 0708.1242](https://arxiv.org/abs/0708.1242v2)
- Ishibashi & Hino 2021, "Stopping criterion for AL based on error stability" (arXiv preprint) [abstract]:
  - The rule guarantees that the change in generalisation error from adding one sample is bounded by the annotation cost.
  - It applies to any Bayesian AL method.
  - The abstract does not name deep models.

  — [arXiv 2104.01836](https://arxiv.org/abs/2104.01836)
- Ishibashi & Hino 2020 (AISTATS, PMLR v108) give a stopping criterion based on deterministic generalisation bounds [snippet; not read]. — [PMLR](https://proceedings.mlr.press/v108/ishibashi20a/ishibashi20a.pdf); [arXiv 2005.07402](https://arxiv.org/pdf/2005.07402)
- Pullar-Strecker, Dost, Frank & Wicker, "Hitting the Target", Machine Learning 113(4) 2024 (arXiv 2021) [text, HTML v1]:
  - Cost measure: C = (1 − a)·m·n + j·l. Here a = accuracy when stopping, j = labels used, l = cost per label, m = cost per misclassification, n = predictions over the model's lifetime.
  - Comparison: 13 criteria, 9 datasets, linear SVM, random forest and one small neural network with a single hidden layer. Batch size fixed at 10.
  - Results: Stabilizing Predictions stops near the point where performance saturates. Classification change stops later and suits settings where misclassification is expensive.
  - OBSV was not evaluated: it relies on passive random sampling.
  - Future work they suggest: "train a model to use as the condition".

  — [arXiv 2110.03802](https://arxiv.org/abs/2110.03802); [HTML](https://arxiv.org/html/2110.03802v1); [Springer, MLJ](https://link.springer.com/article/10.1007/s10994-022-06253-1); [code](https://github.com/zacps/al-stopping-conditions)

**Technology-assisted review (TAR) stopping**
- Cormack & Grossman, SIGIR 2016 [snippet]:
  - Target method: draw a random set of relevant documents and search until it is found. It claims 95 % reliability for at least 70 % recall.
  - Knee method: a geometric rule on the gain curve. It reaches similar reliability with less effort.
  - Budget method: a variant of the knee method.

  — [Cormack & Grossman 2016 PDF](https://plg.uwaterloo.ca/~gvcormac/reliability/cormackgrossman16.pdf)
- Callaghan & Müller-Hansen 2020, Systematic Reviews 9:273 [snippet]:
  - A hypergeometric test of the hypothesis "recall is below the target". Screening stops when that hypothesis is rejected.
  - Average work saved 17 %.
  - Earlier methods gave inconsistent recall.

  — [PMC7700715](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7700715/)
- Yang, Lewis & Frieder 2021 (DocEng '21) propose Quant and QuantCI. These rules estimate recall with a model and hit a range of recall targets while cutting review cost [abstract]. — [arXiv 2106.09871](https://arxiv.org/abs/2106.09871)
- Other TAR rules [snippet / listed in related work]:
  - Point-process stopping (Stevenson & Bin-Hezam 2023).
  - Chao's estimator.
  - SCAL, AutoStop, SD-training and SD-sampling, and the IP-H counting process.

  — [arXiv 2311.08597](https://arxiv.org/pdf/2311.08597); [arXiv 2404.01176](https://arxiv.org/pdf/2404.01176); related-work list in [arXiv 2505.01907](https://arxiv.org/html/2505.01907v2)

**Recent (2024–2026) fixed rules outside NLP**
- Kurinchi-Vendhan & Beery, arXiv 2606.03821 (June 2026) [text]:
  - Transductive active labelling in ecology, with a linear probe on frozen DINOv3 / Perch embeddings.
  - Four rules: prediction stability (δ = 0.01), an inductive threshold (τ = 0.95), discovery stability, and a hybrid of the last two.
  - "Prediction stability consistently stops early." The hybrid is "the most practical default".
  - Cost is counted as the fraction of the pool labelled, including the validation labels.

  — [arXiv 2606.03821](https://arxiv.org/html/2606.03821)
- A 2025 graph AL paper gives a stopping signal with no hyperparameters, for when the graph has been explored enough [snippet]. — [arXiv 2510.25892](https://arxiv.org/html/2510.25892)

### Inferences
- The rules fall into four families. Thresholds on confidence or uncertainty. Stability on a stop set (SP, classification change). Slope of the learning curve (performance or uncertainty convergence). Explicit cost trade-offs (OBSV, error stability, the Pullar-Strecker cost measure). TAR adds recall-target rules (target, knee, hypothesis tests, estimators).
- Every rule above is hand-made with fixed thresholds, except those in Key question 2.
- Only three lines of work put annotation cost into the stopping objective by design: Dimitrakakis & Savu-Krohn, Ishibashi & Hino, and the Pullar-Strecker cost measure. In TAR, cost is the number of documents reviewed, set against a recall target.
- No rule in this section changes how many labels to take per round. The batch size is fixed (for example 10 in Pullar-Strecker) or one document per step.

### Gaps
- I did not read the full texts of Vlachos 2008, Zhu et al. 2008, Laws & Schütze 2008 or Bloodgood & Vijay-Shanker 2009. Their details come from Pullar-Strecker's table and search snippets.
- I did not open the CoNLL 2009 ACL Anthology page. The arXiv ID 0907.0785 I tried is a different paper; 1409.5165 is the right one per the search result.
- "Kurz/Beatty" in the brief: I found Beatty et al. 2019 and Kurlandski & Bloodgood 2022 (likely the intended "Kurz…"). I found no stopping paper by an author named Kurz.
- Not checked: Ghayoomi 2010 (VM/EVM), Fu & Yang 2015 (SSNCut), and other Bayesian sequential-analysis stopping work outside these sources.

## Key question 2: Has anyone learned the stopping decision, and combined it with choosing how many to label per round?

### Takeaway
A learned stopping decision exists. There is a regression model trained on simulated AL traces (drug–target prediction, 2015). There are RL STOP/CONTINUE agents in TAR (RLStop 2024, GRLStop 2025). A learned per-round batch size also exists (ABAS-RAL, an RL agent for CIFAR/MNIST, 2026). I found no paper where one learned controller sets the per-round labelling budget and also decides when to stop, with annotation cost in the reward. I found none for segmentation either. RL methods for AL (including segmentation) learn *which* samples to label under a fixed budget, and the episode ends when the budget is spent.

### Cited Findings
**Learned stopping**
- Temerinac-Ott, Naik & Murphy, RECOMB 2015 (oral) [abstract]:
  - They train a regression model on AL traces from simulated drug–target matrices. It predicts the learner's accuracy.
  - Stopping criteria built on that model save up to 40 % of experiments on 4 datasets.
  - This is a supervised, meta-learned stopping rule. It does not choose the batch size.

  — [arXiv 1504.02406](https://arxiv.org/abs/1504.02406)
- Kottke et al. (arXiv 1901.10338) cite Naik et al. They build features from the model at several time points and train a regression that maps them to model performance [snippet; Naik et al. not read]. — [arXiv 1901.10338](https://arxiv.org/pdf/1901.10338)
- Bin-Hezam & Stevenson, RLStop, SIGIR 2024 [abstract]:
  - An RL agent walks down a ranked document list and chooses to stop or continue, aiming to stop when a target recall is reached.
  - They say it is the first use of RL for TAR stopping.
  - It beats many baselines on CLEF e-Health, TREC Total Recall and RCV1.

  — [arXiv 2405.02525](https://arxiv.org/abs/2405.02525); [code](https://github.com/ReemBinHezam/RLStop)
- Bin-Hezam & Stevenson, GRLStop, SIGIR 2025 [text]:
  - Actions: STOP or CONTINUE only.
  - State: the share of relevant documents in each of 100 fixed batches (examined ones observed, the rest estimated by a classifier), plus the target recall.
  - Reward: peaks at the target batch and falls on either side. Cost is implicit; no per-document penalty.
  - "The number of batches is fixed at 100"; batch size is not an action.
  - One model serves targets 0.7–1.0. It is Pareto-optimal in almost every case but often misses recall 1.0.

  — [arXiv 2505.01907](https://arxiv.org/html/2505.01907v2)
- Pullar-Strecker et al. 2024 name "train a model to use as the condition" as future work. So in their survey of 13 criteria no learned stopping rule had been tested [text]. — [arXiv 2110.03802](https://arxiv.org/html/2110.03802v1)

**Learned per-round batch size**
- Lazaridis, Psaltis, Dimou & Daras, ABAS-RAL (ICIP 2026 satellite workshop LBDL II, published 29 Jun 2026) [abstract]:
  - An initial phase sets benchmarks (target precision, annotation-budget thresholds).
  - An RL agent then changes the AL batch size as the run goes. A search snippet says it uses two policies: one for precision/budget, one for batch size.
  - Tested on CIFAR-10, CIFAR-100 and MNIST.
  - The abstract does not say whether there is a stop action or what the reward is.

  — [Zenodo 21024846](https://zenodo.org/records/21024846); [OpenReview forum (not readable, captcha)](https://openreview.net/forum?id=pRUxNDrfvk)
- Adachi et al., AISTATS 2024 (AdaBatAL): the batch size adapts to meet a fixed quadrature-precision target. This is a probabilistic-numerics method, not RL, and has no stop decision [snippet]. — [arXiv 2306.05843](https://arxiv.org/abs/2306.05843); [PMLR v238](https://proceedings.mlr.press/v238/adachi24b/adachi24b.pdf)

**RL / learned acquisition with a fixed budget or fixed end (no learned stop)**
- Casanova, Pinheiro, Rostamzadeh & Pal, ICLR 2020, "Reinforced active learning for image segmentation" [abstract]:
  - A DQN agent picks small image regions to label for semantic segmentation (Cityscapes).
  - It needs about 30 % less extra labelled data than the best baseline.
  - The abstract has no stop action and no cost term.

  — [arXiv 2002.06583](https://arxiv.org/abs/2002.06583)
- Fang et al. 2017 (EMNLP) and Konyushkova et al. 2018 ("Discovering general-purpose AL strategies") [snippet]:
  - Both frame AL as an MDP.
  - Episodes end when the budget runs out or a terminal state is reached.
  - Konyushkova uses a reward of −1 per step until the terminal state, so the agent learns to reach it with few labels. This is cost per label, but the end is fixed, not chosen.

  — [arXiv 1708.02383](https://arxiv.org/pdf/1708.02383); [arXiv 1810.04114](https://arxiv.org/abs/1810.04114v2)
- Pardo et al., BAOD (object detection, arXiv 2019) [abstract]:
  - Under a fixed annotation budget, it chooses which images to annotate and whether each gets strong or weak labels.
  - The abstract says a hand-made optimisation beat the learning-based selection.
  - It mentions no stop action.

  — [arXiv 1904.05443](https://arxiv.org/abs/1904.05443)
- Active feature acquisition (a related problem, not labelling) has a real STOP action. The agent stops when it has enough information and gets a terminal penalty from its prediction error [snippet]. — [Survey arXiv 2502.11067](https://www.alphaxiv.org/abs/2502.11067)

### Inferences
- The planned controller combines three things that each exist separately:
  - a learned stop (Temerinac-Ott 2015; RLStop/GRLStop, TAR only, ranked lists, not model training);
  - a learned batch size (ABAS-RAL, image classification, no stop stated);
  - an explicit label-cost vs error-cost objective (Dimitrakakis & Savu-Krohn; Pullar-Strecker), never learned.

  In these searches I found no paper that combines all three, or even budget + stop. That is a claim from about 30 searches, not proof.
- Closest precedents to cite and set apart:
  - GRLStop: a learned STOP/CONTINUE with a cost/recall trade-off, but with fixed batches and no model training in the loop.
  - ABAS-RAL: an RL batch size.
  - Pullar-Strecker's cost measure: an obvious reward for the controller. C = (1−a)·m·n + j·l maps to IoU/F1 loss × use cost + labels × cost per label.
- Note for our own paper (from HANDOFF, not literature): the paper's existing dyn_rl budget head barely moved (scale 1.01–1.04), and its budget was not sampled. A "learned budget" claim needs a controller that actually varies the budget.

### Gaps
- ABAS-RAL: I read the Zenodo abstract only. I did not read its reward, whether it has a stop action, or its model/task. The OpenReview page did not load, so its review status is unknown.
- Naik et al. (meta-learned performance model): only seen through Kottke et al.; no reference or URL checked.
- I found no learned stopping rule (RL or supervised) tested with deep networks on images. Searches in other phrasings (e.g. "learning to stop" + "batch-mode", "terminal action" + "acquisition") may still find some.

## Key question 3: Which stopping work covers deep networks or image segmentation, and which uses an explicit annotation-cost vs performance trade-off?

### Takeaway
Stopping work for deep AL is thin. Surveys say most deep AL uses a fixed budget or iteration cap. I found one stopping paper aimed at deep medical segmentation: PDSC, SPIE Medical Imaging 2026. From the snippet it fits a curve to validation loss, and it may be about stopping training rather than stopping labelling. Explicit annotation-cost vs error-cost trade-offs appear in Dimitrakakis & Savu-Krohn, Ishibashi & Hino and Pullar-Strecker, all on non-deep or shallow models. Pullar-Strecker's largest model is one hidden layer. For segmentation, cost is usually a click or region count, used as a budget ceiling, not as a stopping objective.

### Cited Findings
- Deep AL surveys [snippet]:
  - Most deep AL methods use a preset stopping rule, such as an iteration cap or a minimum change in accuracy, which may stop at the wrong point (Ren et al. survey).
  - Stabilizing Predictions needs no extra labels.

  — [A Survey of Deep Active Learning, arXiv 2009.00236](https://arxiv.org/pdf/2009.00236)
- A 2024 deep AL survey says few studies design stopping strategies for deep AL, and points to two in document classification [snippet; PDF not readable by my tool]. — [arXiv 2405.00334](https://arxiv.org/pdf/2405.00334)
- Hino's 2020 review says the best stopping criterion depends on the trade-off between labelling cost and the gain in accuracy. It also says stopping needs self-contained statistics, with no separate holdout set [snippet]. — [Active Learning: Problem Settings and Recent Developments, arXiv 2012.04225](https://arxiv.org/pdf/2012.04225)
- PDSC ("a dynamic stopping criterion for active learning in medical image segmentation: a multi-dataset evaluation"), SPIE Medical Imaging 2026, proc. 13925 [snippet only]:
  - It fits a Chebyshev polynomial to the validation loss and watches the smoothed gradient.
  - It uses a 3D U-Net on three Medical Segmentation Decathlon tasks (spleen, liver, lung).
  - It is compared with fixed-epoch training and early stopping.
  - Those baselines suggest it may stop *training within a round*, not the labelling loop. Not confirmed: the full page did not load.

  — [SPIE presentation page](https://spie.org/medical-imaging/presentation/PDSC--a-dynamic-stopping-criterion-for-active-learning-in/13925-57); [SPIE Digital Library DOI 10.1117/12.3085817](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/13925/139251N/PDSC--a-dynamic-stopping-criterion-for-active-learning-in/10.1117/12.3085817.full)
- PAAL (IJCAI 2024, medical segmentation) starts the next query only after 10 epochs without gain. This is a trigger inside training, not a stop for labelling [snippet]. — [arXiv 2405.00452](https://arxiv.org/abs/2405.00452); [IJCAI 2024](https://ijcai.org/proceedings/2024/540)
- A biomedical segmentation AL paper lists practical stops: reaching a target Dice, or a maximum annotation effort [snippet]. — [ResearchGate](https://www.researchgate.net/publication/362225022_Deep_active_learning_for_suggestive_segmentation_of_biomedical_image_stacks_via_optimisation_of_Dice_scores_and_traced_boundary_length)
- Budd et al., survey of AL / human-in-the-loop for medical images: stop when the cost of more training outweighs the cost of the current model's errors. This is a principle, not a method [snippet]. — [arXiv 1910.02923](https://arxiv.org/pdf/1910.02923)
- CEREALS (region-based AL for segmentation) [snippet]:
  - Its stopping criterion is met when the pool is used up.
  - It learns a model of the click cost per region.

  — [arXiv 1810.09726](https://arxiv.org/pdf/1810.09726)
- Best-practices paper for AL in segmentation: AL with a low annotation budget can be very volatile, and in some cases AL is not needed at all [snippet]. — [arXiv 2302.04075](https://arxiv.org/pdf/2302.04075)
- Explicit cost trade-offs [abstract/text, see Key question 1]:
  - Dimitrakakis & Savu-Krohn 2008: label cost + expected performance.
  - Ishibashi & Hino 2021: error change bounded by annotation cost.
  - Pullar-Strecker et al. 2024: label cost, misclassification cost, model lifetime. Shallow models only: SVM, RF, one hidden-layer NN.

  — [arXiv 0708.1242](https://arxiv.org/abs/0708.1242v2); [arXiv 2104.01836](https://arxiv.org/abs/2104.01836); [arXiv 2110.03802](https://arxiv.org/html/2110.03802v1)
- Kurinchi-Vendhan & Beery 2026 use deep frozen encoders (DINOv3) with a linear probe. Cost is the fraction of the pool labelled. The task is classification, not segmentation [text]. — [arXiv 2606.03821](https://arxiv.org/html/2606.03821)

### Inferences
- Stopping for deep segmentation AL is close to open ground. I found no labelling-loop stopping rule tested on deep segmentation, with the possible exception of PDSC, whose scope is unclear.
- The cost-based stopping work does not involve deep networks and uses accuracy for classification. Moving it to segmentation needs a per-image or per-pixel error cost. For cracks this would be missed crack length or IoU loss, and our earlier review "Missed cracks vs false alarms" found no published exchange rate.
- Stop-set rules (SP, classification change) need a representative unlabelled stop set (Kurlandski & Bloodgood). For deep segmentation, agreement could be pixel-level or mask-IoU between rounds. I found no paper doing this.
- Baselines a reviewer would expect next to a learned controller:
  - a fixed budget/cap;
  - Stabilizing Predictions (adapted to masks);
  - a learning-curve slope (Laws & Schütze style);
  - an oracle stop at the Pullar-Strecker cost optimum, with known m, n, l.

### Gaps
- PDSC: full text and abstract not read (SPIE page did not load). Whether it stops labelling or training is unknown.
- The two document-classification stopping strategies cited by the 2024 deep AL survey (arXiv 2405.00334) are not identified: the PDF did not parse.
- No source found that gives real annotation-time cost per crack image or region in a stopping objective. CEREALS learns click costs, but for selection, not stopping.
- Not covered: Bayesian optimal-stopping papers after 2021 beyond Ishibashi & Hino, and stopping in active learning for object detection.
