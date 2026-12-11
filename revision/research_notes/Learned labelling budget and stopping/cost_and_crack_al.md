# Cost-sensitive active learning with real annotation cost, and active learning for crack / infrastructure inspection

Notes for a novelty check (written 11 Dec 2026). The planned method is a learned controller that sets the per-round labelling
budget and the stop point for deep crack segmentation, with annotation cost (for example traced crack length or annotation time)
in the reward.

How I read things: "abstract read" means I read the abstract or record text myself (publisher page, arXiv, or the OpenAlex
record, which holds the publisher abstract). "Snippet only" means I saw only a search-engine summary. Anything not read is in
Gaps or marked "unread". Many of the details below come from abstracts, not full texts.

## Q1. Cost-sensitive AL that uses measured or predicted annotation time/cost, especially for segmentation. Does any of it decide how much to label per round or when to stop?

### Takeaway
Cost-sensitive AL with measured or predicted annotation cost is well established: in NLP since 2007–2009, in vision since about
2009–2010, and in segmentation since 2018 (CEREALS, Kuo et al., MetaBox+, Cai et al.). In everything I read, the cost model is
used to choose *which* items (images, regions, annotation types) to label under a budget that is fixed or set by the user. None of
the segmentation papers I read learns the per-round budget or the stop point. The nearest exceptions are outside segmentation:
adaptive batch size (Chakraborty et al. 2014, classification), budgeted batches where the budget is given (Vijayanarasimhan et al.
2010), and cost-based stopping rules (Pullar-Strecker et al. 2022; Kottke et al. 2023). These are optimisation or heuristic
rules, not learned controllers.

### Cited Findings

**Classic cost-sensitive AL (NLP, classification)**
- Settles, Craven & Friedland (2008), "Active Learning with Real Annotation Costs" (NIPS workshop). Abstract read: most AL work
  assumes every label costs the same; where costs vary, fewer labelled instances does not mean lower cost. It is an empirical
  study of annotation cost in four real domains with human annotators. — [PDF](https://www.cs.cmu.edu/~bsettles/pub/settles.nips08ws.pdf) (abstract read from its [OpenAlex record](https://api.openalex.org/works?search=Active%20Learning%20with%20Real%20Annotation%20Costs))
- Haertel, Ringger, Seppi & Carroll (2008), ACL. Abstract read: AL assumes each datum costs the same, which is false for
  sequences. They build an hourly cost model from an annotation user study to estimate time per sentence, and judge AL methods
  by time spent. The best AL method depends on how cost is measured. 77 % fewer hours than random to reach 96.5 % tag accuracy on
  the Penn Treebank. — [ACL / DOI 10.3115/1557690.1557708](https://doi.org/10.3115/1557690.1557708)
- Arora, Nyberg & Rosé (2009). Abstract read: annotation-cost estimation for AL with several annotators (movie reviews with
  rationale annotations). Instance, annotator and task features all matter for an accurate cost estimator. — [DOI 10.3115/1564131.1564136](https://doi.org/10.3115/1564131.1564136)
- Haertel (2013), PhD thesis. Abstract read: builds a cost model from real annotation data (user study) and proposes a
  "return-on-investment" AL that picks instances with the most benefit per unit cost. — [OpenAlex record](https://api.openalex.org/works?search=Practical%20Cost-Conscious%20Active%20Learning%20for%20Data%20Annotation%20in%20Annotator-Initiated%20Environments)
- Kapoor, Horvitz & Basu (2007), IJCAI, "Selective supervision". Abstract read: value-of-information AL for Gaussian-process
  classifiers that guides human labelling effort for the largest gain per unit of work (voice-message classification). The
  abstract does not say whether it decides when to stop; that is unread. — [IJCAI 2007](https://www.ijcai.org/Proceedings/07/Papers/140.pdf) (abstract read from its [OpenAlex record](https://api.openalex.org/works?search=Selective%20supervision%20guiding%20supervised%20learning%20with%20decision-theoretic%20active%20learning))
- Wei et al. (2019), JAMIA, Cost-CAUSE. Abstract read: cost-aware AL for clinical named entities; annotation cost estimated
  from lexical and syntactic features and combined with informativeness; checked by simulation and a user study. — [DOI 10.1093/jamia/ocz102](https://doi.org/10.1093/jamia/ocz102)
- Tsou & Lin (2019), "Annotation cost-sensitive active learning by tree sampling", Machine Learning. Title and venue only; abstract
  unread. — [DOI 10.1007/s10994-019-05781-7](https://doi.org/10.1007/s10994-019-05781-7)

**Vision: predicted cost and budgeted batches**
- Vijayanarasimhan & Grauman, "Cost-sensitive active visual category learning", IJCV 2010 (abstract not in the record). From
  Vijayanarasimhan's thesis abstract (read): "cost-sensitive multi-level active learning, where the expected informativeness of
  any candidate image annotation is weighed against the predicted cost of obtaining it in order to choose the best annotation at
  every iteration", plus "budgeted batch active learning". — [IJCV DOI 10.1007/s11263-010-0372-4](https://doi.org/10.1007/s11263-010-0372-4); [thesis record](https://api.openalex.org/works?search=Active%20visual%20category%20learning%20Vijayanarasimhan)
- Vijayanarasimhan, Jain & Grauman (2010), CVPR, "Far-sighted active learning on a budget". Abstract read: at each iteration the
  learner picks a set of examples that meets a given budget of supervision, "determined by the funds (or time) available".
  Budgeted selection is a continuous optimisation that includes the predicted change in the model. **The per-round budget is an
  input, not learned.** — [DOI 10.1109/cvpr.2010.5540055](https://doi.org/10.1109/cvpr.2010.5540055)

**Segmentation: cost models**
- Mackowiak et al. (2018), CEREALS, BMVC. Abstract read: annotators label a few automatically chosen regions; selection combines
  an information measure with an annotation-effort estimate from a "learned cost model". Reaches 95 % of full-supervision mIoU on
  Cityscapes with about 17 % of the annotation effort. The abstract does not say how many regions per round or when to stop. — [arXiv 1810.09726](https://arxiv.org/abs/1810.09726)
  - Snippet only (search summary of the PDF): no segmentation dataset gives annotation costs, so CEREALS approximates cost by
    clicks and trains the cost model on earlier human click data. — [arXiv PDF](https://arxiv.org/pdf/1810.09726)
- Kuo, Häne, Yuh, Mukherjee & Malik (2018), MICCAI, "Cost-sensitive active learning for intracranial hemorrhage detection".
  Snippet only: query-by-committee plus a per-example prediction of labelling time, to pick the most benefit per unit of effort;
  better than uniform-cost AL and random under a fixed labelling budget. A secondary review says it matched a full-data model
  with 50 % of the data and 20 % of the annotation cost (not checked against the paper). — [arXiv 1809.02882](https://arxiv.org/pdf/1809.02882); [MICCAI DOI 10.1007/978-3-030-00931-1_82](https://doi.org/10.1007/978-3-030-00931-1_82)
- Colling, Roese-Koerner, Gottschalk & Rottmann (2021), MetaBox+, ICPRAM. Snippet only: a meta-regression predicts the IoU of
  each predicted segment; a priority map joins low predicted IoU with low estimated click count; "a simple but practical method
  for annotation cost estimation"; 95 % of full mIoU on Cityscapes with 10.47 % / 32.01 % of the annotation effort (two
  networks). — [arXiv 2010.01884](https://arxiv.org/pdf/2010.01884)
- Cai, Xu, Liew & Foo (2021), CVPR. Abstract read: measures annotation cost in clicks; shows that measuring cost as the share of
  labelled pixels under-estimates superpixel AL; superpixels beat "rectangle+polygon" on Cityscapes and PASCAL VOC with
  click-based cost; adds a class-balanced acquisition. "Highlight[s] the importance of using realistic annotation costs." — [DOI 10.1109/cvpr46437.2021.01084](https://doi.org/10.1109/cvpr46437.2021.01084)
- Kim, Oh, Hwang & Kwak (2023), ICCV, adaptive superpixels. Abstract read: one dominant label per superpixel "requires fewer
  clicks"; adds a sieving step for noisy labels. — [DOI 10.1109/iccv51070.2023.00093](https://doi.org/10.1109/iccv51070.2023.00093)
- ESA (entity-superpixel annotation), arXiv 2408.13491. Snippet only: claims about 40 clicks per image versus 5,000 for
  conventional methods. Authors' own claim, not checked. — [arXiv 2408.13491](https://arxiv.org/pdf/2408.13491)
- M-Net, "Task agnostic cost prediction module for semantic labeling in active learning" (IEEE). Snippet only: a cost-prediction
  module places clicks with Harris corners and uses a multi-armed bandit to lower annotation cost while keeping performance. — [IEEE 10281434](https://ieeexplore.ieee.org/document/10281434/)
- nnActive (arXiv 2511.19183, Nov 2025). Snippet only: many AL papers do not show how much effort is really saved over random;
  proposes "Foreground Efficiency", weighting foreground voxels more because background is cheap to label. — [arXiv 2511.19183](https://arxiv.org/html/2511.19183)
- Point-cloud AL (arXiv 2512.05759, Dec 2025). Snippet only: argues labelled surface area is a better proxy for human effort than
  point counts, and reports annotation time. — [arXiv 2512.05759](https://arxiv.org/html/2512.05759)

**Choosing the annotation type under a budget**
- Gamazo Tejero et al. (2023), CVPR, "Full or Weak annotations?" (arXiv 2303.11678). Abstract read: splits a fixed budget between
  full segmentation labels and cheaper classification labels; estimates the best mix by modelling the expected improvement of the
  final model; works sequentially over "budget-fractions". Total budget given; no stopping rule in the abstract. — [arXiv 2303.11678](https://arxiv.org/abs/2303.11678)
- Matsuo et al. (2025), CVPR, ISO "Instance-wise Supervision-level Optimization" (arXiv 2503.06517). Abstract read: chooses which
  instances to label and at what supervision level (weak vs full), with a value-to-cost ratio and a diversity constraint, "within
  a fixed annotation budget". Experiments are classification. No per-round budget or stopping in the abstract. — [arXiv 2503.06517](https://arxiv.org/abs/2503.06517)
- Pardo, Xu, Thabet & Ghanem (2021), BAOD "Budget-Aware Object Detection". Abstract read: given a fixed budget, chooses which
  images to annotate and with which annotation type (strong or weak); a hand-crafted optimisation beat random, uncertainty
  sampling and AL. — [DOI 10.52591/lxai202106254](https://doi.org/10.52591/lxai202106254)
- Hu, Lipton, Anandkumar & Ramanan (2018), "Active Learning with Partial Feedback". Abstract read: the learner chooses both the
  example and which yes/no question to ask (classification). — [arXiv 1802.07427](https://doi.org/10.48550/arxiv.1802.07427)

**How much per round / when to stop (cost-aware, not segmentation)**
- Chakraborty, Balasubramanian & Panchanathan (2014), TNNLS, "Adaptive Batch Mode Active Learning". Abstract read: most work uses
  "static or heuristic batch size selection"; they propose two optimisation frameworks where "the batch size as well as the
  selection criteria are c[omputed together]" (the abstract cut off here). Classification, not segmentation; the batch size comes
  from optimisation, not a learned policy. — [DOI 10.1109/tnnls.2014.2356470](https://doi.org/10.1109/tnnls.2014.2356470)
- Faulds (2022). Abstract read: adaptive batch size for regression AL (B-EMCM), with a per-iteration stop rule from SGD error
  estimates. — [DOI 10.15864/jmscm.4101](https://doi.org/10.15864/jmscm.4101)
- Pullar-Strecker, Dost, Frank & Wicker (2022), Machine Learning, "Hitting the target: stopping active learning at the cost-based
  optimum". Abstract read: the best stop point is a domain-dependent trade-off between accuracy and number of labels; no criterion
  is best everywhere; gives recommendations for which stopping criterion to use. — [DOI 10.1007/s10994-022-06253-1](https://doi.org/10.1007/s10994-022-06253-1)
- Kottke, Sandrock, Krempl & Sick (2023), LNCS. Abstract read: formalises the cost-optimal stop point for transductive AL (label
  cost vs using the classifier's prediction) and gives a selection strategy with a stopping criterion. — [DOI 10.1007/978-3-031-26412-2_29](https://doi.org/10.1007/978-3-031-26412-2_29)
- Ishibashi & Hino, "Stopping criterion for active learning based on error stability" (arXiv 2104.01836). Snippet only: bounds the
  change in generalisation error by the annotation cost; for Bayesian AL. — [arXiv 2104.01836](https://arxiv.org/abs/2104.01836)
- Laws & Schütze (2008), COLING. Abstract read: three stopping criteria for NER AL; gradient-based stopping stops reliably, near
  best performance, about 20 % of the data. — [DOI 10.3115/1599081.1599140](https://doi.org/10.3115/1599081.1599140)

### Inferences
- Using annotation cost in AL is not new, and neither is using a *learned* or *predicted* cost model, including for segmentation
  (CEREALS, Kuo et al., MetaBox+). A novelty claim cannot rest on "cost-aware AL for segmentation".
- In every segmentation paper I read, the cost model shapes the ranking (value per cost) under a given budget. Deciding the
  budget size per round, or stopping, from a learned policy with cost in the reward is not in any segmentation paper I read.
- Cost proxies in segmentation are clicks (Cai; CEREALS; MetaBox+), pixels, or surface area. I found no paper that uses traced
  polyline length as the cost of crack annotation. This is a possible point of difference, but see Gaps.

### Gaps
- Not checked: Tomanek & Hahn's annotation-time papers (e.g. eye-tracking / cost-sensitive NER, ~2009–2010). I could not reach
  their records (rate limits). Vijayanarasimhan & Grauman CVPR 2009 ("What's it going to cost you?", predicted annotation time
  for segmentation-type labels) was not read; the query was rate-limited.
- Kuo et al. and MetaBox+ are from search snippets, not their abstracts. Check whether Kuo's time predictor or batch size changes
  per round.
- The CEREALS cost-model details (click data source) are from a search snippet of the PDF.
- I did not find a paper that reports real per-image annotation time for crack masks or polylines. A dataset with such times
  might exist; I did not find one.

## Q2. Active learning for crack, pavement, concrete, bridge, tunnel or infrastructure defect segmentation/detection. Does any have a learned or dynamic budget, a stopping rule, or a cost model?

### Takeaway
I found a small set of crack and infrastructure AL papers (2017–2025): Feng et al. 2017, Zheng et al. 2022 (CACAIE), Chow et al.
2023 (SHM), Ding et al. 2024 (ACS-Former, Automation in Construction), Pantoja-Rosero et al. 2024 (Automation in Construction),
Wu et al. 2025 (tunnel lining), and Li et al. 2025 (GPR pavement). All of them choose *which* images or regions to label
(uncertainty, difficulty, diversity, partial annotations). None of the abstracts I read describes a learned or dynamic per-round
budget, a learned stopping rule, or a model of annotation time or cost. The one explicit stopping rule (Chow et al. 2023) is fixed:
repeat until the pool is labelled or the target performance is reached. I found no RL-based AL for cracks other than the authors'
own earlier paper (not covered here).

### Cited Findings
- Feng, Liu, Kao & Lee (2017), "Deep Active Learning for Civil Infrastructure Defect Detection and Classification", ASCE
  Computing in Civil Engineering workshop; MERL TR2017-034. Snippet only: a deep residual network for defect detection and
  classification, retrained as labelled batches come in under an AL strategy; motivated by "limited labeling resources (i.e.,
  experts)". Related patent US 10,417,524. — [MERL TR2017-034](https://merl.com/publications/TR2017-034); [patent](https://patents.google.com/patent/US10417524)
- Zheng, Gao, Lu & Mosalam (2022), CACAIE 37(9):1089–1108, CAL-ISM. Abstract read: four steps: pretraining a classification
  model, retraining with semi-supervised AL, pixel-level crack segmentation, crack-width measurement; validated on a bridge
  column specimen and field bridge monitoring. The AL is in the *classification* step. No budget rule, stopping rule or cost model
  in the abstract. — [DOI 10.1111/mice.12851](https://doi.org/10.1111/mice.12851)
- Chow et al. (2023), Structural Health Monitoring 22(5), "An active learning framework featured Monte Carlo dropout strategy for
  deep learning-based semantic segmentation of concrete cracks from images". Abstract read: MC-dropout uncertainty picks
  high-uncertainty crack images; "the aforementioned processes can be repeated until all instances in the data pool are
  completely annotated or the target performance is attained" (a fixed stop rule). With about 25 % of the training data, IoU 0.930
  (about 99.2 % of full data, 10,000 images). Author order: OpenAlex lists the first author as "Jun Kang Chow"; an earlier project
  note named this paper "Kang, C.J. et al. 2023". Check the SAGE page. — [DOI 10.1177/14759217221150376](https://doi.org/10.1177/14759217221150376)
- Ding, Shu, Debono, Prakash, Seychell & Borg (2024), Automation in Construction 168:105829, ACS-Former. Record text read: a
  feature-pyramid transformer plus "boundary difficulty-aware active learning (BDAL) to select informative images for labeling";
  climbing robot; field tests on in-service bridges, cracks under 0.2 mm. Budget per round, stopping and cost model not given in
  the record; full text restricted (unread). — [OAR@UM record](https://www.um.edu.mt/library/oar/handle/123456789/127702); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S092658052400565X)
  - Conflict: one search summary said ACS-Former appeared in CACAIE vol. 40 (2025). The University of Malta record says
    Automation in Construction vol. 168 (2024). I trust the library record; the CACAIE claim is unverified.
- Pantoja-Rosero, Chassignet, Rezaie, Koziński et al. (2024), Automation in Construction, "Partial annotations in active learning
  for semantic segmentation". Abstract read: partial annotations guided by earlier models' predictions and uncertainties;
  targets both highly uncertain regions and low-uncertainty regions that often hold false positives and negatives; "significantly
  reduces manual annotation efforts and training time". Civil-engineering use (damage assessment). Whether effort is measured as
  time is unread. — [DOI 10.1016/j.autcon.2024.105828](https://doi.org/10.1016/j.autcon.2024.105828)
- Wu, Zhang & Hu (2025), Journal of Shanghai Jiao Tong University, "Integration of Active Learning for Apparent Disease Detection
  in Subway Tunnel Lining". Page read (summary): three stages: (1) a classifier filters out non-defect samples; (2)
  classification probability and IoU estimate difficulty, harder samples chosen; (3) geometric similarity in feature space for
  diversity. 17 % of samples gave 94.0 % accuracy relative to labelling all target-class samples. No budget rule, stopping or
  cost model on the page. — [JSJTU](https://xuebao.sjtu.edu.cn/EN/10.16183/j.cnki.jsjtu.2025.079)
- Li, Wang, Zhang, Feng et al. (2025), Journal of Infrastructure Systems, GPR pavement defects. Abstract read: entropy, least
  confidence and a combined criterion; entropy reached mAP 88.06 % with 393 images (53 % of the initial model's data); about 47 %
  lower annotation cost (cost = number of images). Detection on radar images, not surface cracks. — [DOI 10.1061/jitse4.iseng-2570](https://doi.org/10.1061/jitse4.iseng-2570)
- Bridge inspection video with self-training and AL (NSF PAR 10291396). Snippet only: inspector annotation budgets are strict, so
  annotation should not be left fully to them. Title and venue unread. — [NSF PAR](https://par.nsf.gov/servlets/purl/10291396)
- Element AI / PyTorch blog, road-defect detection with MC-dropout and BALD. Snippet only; a blog, not peer-reviewed. — [Medium](https://medium.com/pytorch/road-defect-detection-using-deep-active-learning-98d94fe854d)
- Reviews: the crack-detection learning-paradigms review (arXiv 2508.10256) lists supervised, semi-, weakly-supervised, domain
  adaptation, few-shot, unsupervised and foundation-model methods; in the first 100,000 characters I read there was no AL
  section. — [arXiv 2508.10256](https://arxiv.org/html/2508.10256v2). A 2025 tunnel-lining review (276 papers, 2018–2024) names
  "high costs of data collection and annotation" as a main challenge (abstract read). — [DOI 10.1093/iti/liaf013](https://doi.org/10.1093/iti/liaf013)

### Inferences
- In crack and infrastructure AL, the open space is the *how much* and *when to stop* side, and real annotation cost. Selection
  criteria (uncertainty, boundary difficulty, partial regions, diversity) are already covered.
- In this literature, "annotation cost saved" means fewer images. None of the abstracts measures time or crack length.

### Gaps
- Full texts unread for ACS-Former, Zheng 2022, Chow 2023 and Pantoja-Rosero 2024. Their budget per round, stopping and cost
  details may be in the methods sections. Abstracts do not mention them.
- A secondary reference list cites a 2022 steel-bridge crack segmentation study "with a difficulty learning mechanism" that cut
  preprocessing work by 60 %. I could not find it; unverified.
- My searches for AL in Advanced Engineering Informatics returned nothing relevant. That could be a search gap, not proof of
  absence.
- Possibly missing: Chinese-language journals, conference papers (e.g. IWSHM, ISARC) and 2026 papers not yet indexed.

## Q3. Does any of these set the per-round budget dynamically or stop by a learned rule?

### Takeaway
I found no paper, in segmentation or in crack inspection, where a learned policy sets both the per-round budget and the stop point
with annotation cost in the reward. RL for AL exists, but in what I read it learns *which* samples or regions to pick under a fixed
total budget (Casanova et al. 2020 for segmentation; Konyushkova et al. for general AL). Dynamic batch sizes and cost-based stop
points exist, but they come from optimisation or fixed rules, mostly in classification and NLP. One search summary reached the same
view: "learning both decisions jointly with RL appears to be an open area". That is a search summary, not a source.

### Cited Findings
- Casanova, Pinheiro, Rostamzadeh & Pal (2020), ICLR, "Reinforced Active Learning for Image Segmentation". Snippet only: a modified
  DQN picks small image regions to label; the loop runs until a fixed budget B of labelled regions; a batch variant picks several
  regions per step; about 30 % less extra labelled data than the best baseline on Cityscapes. The total budget is fixed; nothing
  says the policy chooses how many regions per step. — [arXiv 2002.06583](https://arxiv.org/abs/2002.06583v1); [ICLR](https://iclr.cc/virtual/2020/poster/1782)
- Usmani, Watada, Jaafar & Aziz (2021), IEEE Access. Abstract read: a modified deep Q-learning agent picks small image regions for
  segmentation (CamVid, indoor scenes). No budget or stop learning in the abstract. — [DOI 10.1109/access.2021.3136647](https://doi.org/10.1109/access.2021.3136647)
- Konyushkova et al., "Discovering General-Purpose Active Learning Strategies" (arXiv 1810.04114). Snippet only: annotation as a
  Markov decision process; Q-learning of a non-myopic selection strategy; the reward targets annotation cost, and an episode ends at
  98 % of the achievable quality. The stop is a fixed target, not learned. — [arXiv 1810.04114](https://arxiv.org/pdf/1810.04114v2)
- "Pre-training acquisition functions by deep RL for fixed budget AL" (ResearchGate). Snippet only: frames AL as needing both an
  acquisition function and a stopping criterion, but trains for a fixed budget. — [ResearchGate](https://www.researchgate.net/publication/350243240_Pre-Training_Acquisition_Functions_by_Deep_Reinforcement_Learning_for_Fixed_Budget_Active_Learning)
- Adaptive batch size by optimisation: Chakraborty et al. 2014 (classification) — [DOI 10.1109/tnnls.2014.2356470](https://doi.org/10.1109/tnnls.2014.2356470). Budgeted far-sighted batches with a given budget: Vijayanarasimhan et al. 2010 — [DOI 10.1109/cvpr.2010.5540055](https://doi.org/10.1109/cvpr.2010.5540055).
- Stopping in segmentation AL:
  - PDSC (SPIE Medical Imaging, 2025–26). Snippet only: a Chebyshev-polynomial rule on validation loss decides when *training*
    converges within each AL round. It is not an AL stop. — [SPIE](https://spie.org/medical-imaging/presentation/PDSC--a-dynamic-stopping-criterion-for-active-learning-in/13925-57)
  - A 2024 automated AL framework for 3D point-cloud segmentation (PFG). Snippet only: a threshold-based stop; notes that without
    a labelled test set performance cannot be measured directly. — [Springer](https://link.springer.com/article/10.1007/s41064-024-00281-3)
  - Chow et al. 2023 (cracks): fixed target-or-pool-exhausted stop (Q2). — [DOI 10.1177/14759217221150376](https://doi.org/10.1177/14759217221150376)
- Batch size and stopping interact: stopping methods get worse with larger batches (text classification). Snippet only. — [arXiv 1801.07887](https://arxiv.org/pdf/1801.07887)
- Cost-based stop points: Pullar-Strecker et al. 2022 — [DOI 10.1007/s10994-022-06253-1](https://doi.org/10.1007/s10994-022-06253-1); Kottke et al. 2023 — [DOI 10.1007/978-3-031-26412-2_29](https://doi.org/10.1007/978-3-031-26412-2_29); Ishibashi & Hino (snippet) — [arXiv 2104.01836](https://arxiv.org/abs/2104.01836).
- Note: one search summary credited Vlachos (2007) with a cost-based stop ("stop as soon as annotation cost exceeds the estimated
  cost reduction"). As far as I know, Vlachos's criterion is confidence-based. That sentence probably describes Kottke et al. Not
  verified; do not cite it for Vlachos. — [Vlachos 2007 PDF](https://www.cl.cam.ac.uk/~av308/vlachos_active_csl07.pdf)

### Inferences
- The combination in the planned method appears new in what I read: (a) a learned controller for the *per-round budget* and the
  *stop point*, (b) real or traced-length annotation cost in the reward, (c) deep semantic segmentation of cracks. Each part has
  prior work on its own: RL selection (Casanova 2020), predicted cost (CEREALS, Kuo 2018, MetaBox+), adaptive batch size
  (Chakraborty 2014), cost-optimal stopping (Pullar-Strecker 2022, Kottke 2023). A novelty claim should cite all of these and
  claim only the combination and the crack-specific cost.
- Reviewers will likely ask why a learned controller beats a simple cost-based stopping rule or a fixed schedule. The
  stopping-criteria literature (Pullar-Strecker 2022: "no criterion is superior in all applications") suggests the comparison
  should include such rules as baselines.

### Gaps
- No full texts read for Casanova 2020, Konyushkova et al. or the RL-for-fixed-budget paper. Whether any of them varies batch size
  per step is unconfirmed.
- I did not search LLM-agent AL (2024–2026) or "AL for AL" meta-learning papers in depth. A 2025 survey (arXiv 2502.11767) exists
  but is unread.
- Several OpenAlex and arXiv API queries hit rate limits (Tomanek & Hahn; Vijayanarasimhan & Grauman 2009; Ishibashi & Hino;
  extra tunnel AL queries). These should be rerun before a final claim.
