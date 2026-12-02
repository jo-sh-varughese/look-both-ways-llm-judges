<img src="assets/plate.svg" width="100%" alt="Look Both Ways: Measuring and Removing Pair-Specific Position Bias in LLM Judges. Johan S. Varughese, Mar Baselios College of Engineering and Technology, Thiruvananthapuram. Code and data release, 2026. The method in one picture: the judge reads a pair in both orders; the average of its two verdict distributions, mirrored into a common frame, is the nearest position-free judge; a student, the same judge with a LoRA adapter, learns to produce it from one call, without labels. Headline results: the per-pair position effect of Mistral-7B falls by 92% on 1,000 held-out pairs (Llama-3.1-8B 50%, Qwen2.5-7B 37%); one call raises agreement with expert human votes by 7.2 points (p below 0.001), statistically indistinguishable from judging both orders; at half the cost of two-order judging." />

<img src="assets/highlights.svg" width="100%" alt="Highlights. 6 of 7 open judges show position bias that grows with the total length of the pair (Table 1). One quarter of the expected conditional variance of the position effect lower-bounds the error of any correction of a fixed judge's single-order output (Proposition 2). Twice the Jensen-Shannon divergence between the two orders is the distance from a judge to its nearest position-free version, which is the order average that Look Both Ways learns (Proposition 4). Plus 7.7 accuracy points for Mistral-7B from one LBW call, p below 0.001, 76% of the gain a second swapped call would bring (Table 2). Mistral-7B's mean per-pair position effect on SwapBench falls from 0.88 to 0.04 on responses and filler never seen in training (Figure 4). 119,813 two-order verdicts of seven frontier judges analysed with a discordant-pair conditional logit (Section 7.8)." />

<img src="assets/abstract.svg" width="100%" alt="Abstract. Pairwise LLM judges rank models on leaderboards and label preference data for alignment, yet their verdicts depend on which response is shown first. Position bias is commonly treated as a constant of the judge. This paper shows that it is a property of the judged pair, and that the distinction decides which remedies can work. A swap decomposition splits any judge's expected verdict uniquely into an antisymmetric content preference and a symmetric position effect whose pair-specific component no correction of a fixed judge's single-order output can remove. SwapBench measures it: across 7 open judges, position bias grows with the total length of the pair in 6. Look Both Ways removes it without labels: the order-averaged verdict is the unique nearest position-free judge, and LBW trains the judge to compute it from one presentation. On 1,000 held-out pairs LBW cuts the per-pair position effect of Llama-3.1-8B, Qwen2.5-7B and Mistral-7B by 50%, 37% and 92%, beats output calibration, and agrees with expert human votes as often as judging both orders, at half the cost." />

<img src="assets/theory.svg" width="100%" alt="Five results. Theorem 1, swap decomposition: rho equals theta plus half kappa, uniquely, for any judge and verdict scale. Proposition 1, tie coding: scoring a tie as one half is the only coding that measures position bias without error for every judge. Proposition 2, limit of post-hoc correction: the mean squared error of any function of a fixed judge's single-order output is at least one quarter of the expected conditional variance of the position effect. Proposition 3, padding identity: the change in latent primacy from padding both responses equals the difference between the judge's responses to added length in the two slots, exact to 2.2 times ten to the minus 15. Proposition 4, nearest position-free judge: the order average is the unique KL projection of the judge onto judges that commute with the swap, at a distance of twice the Jensen-Shannon divergence." />

<img src="assets/figure.svg" width="100%" alt="Figure 1. Look Both Ways at a glance, for Llama-3.1-8B, Qwen2.5-7B and Mistral-7B. Left: the mean per-pair position effect on 1,000 held-out pairs falls for every judge, most for Mistral-7B. Centre: agreement with MT-Bench expert majorities rises from the base judge's single call to the LBW student's single call, reaching the level of two-order judging. Right: the total-length component of position bias under restatement padding falls for Llama-3.1-8B and Mistral-7B and stays near zero for Qwen2.5-7B." />

<img src="assets/table.svg" width="100%" alt="Tables 2 and 3. For each of three judges, accuracy on 1,000 held-out pairs with 95% intervals, agreement with the two-order verdict, mean per-pair position effect, and agreement with MT-Bench expert majorities, for the single-order base judge, isotonic calibration, Look Both Ways and two-order judging. Llama-3.1-8B: accuracy 68.2, 68.3, 69.6, 70.2; position effect 0.188 to 0.094; experts 77.7, LBW 78.7, two orders 78.5. Qwen2.5-7B: accuracy 74.1, 74.2, 75.4, 76.5; position effect 0.209 to 0.132; experts 78.5, LBW 79.7, two orders 79.9. Mistral-7B: accuracy 58.2, 62.6, 66.0, 68.4; position effect 0.736 to 0.061; experts 67.9, LBW 75.1, two orders 77.0." />

<img src="assets/swapbench.svg" width="100%" alt="Figure 4. Mean per-pair position effect of seven open judges on SwapBench: Mistral-7B 0.88, Phi-3.5-mini 0.36, Qwen2.5-0.5B 0.35, Qwen2.5-7B 0.30, Qwen2.5-1.5B 0.28, Gemma-2-9B 0.27, Llama-3.1-8B 0.24. Look Both Ways students reduce it by 95% for Mistral-7B, 32% for Qwen2.5-7B and 52% for Llama-3.1-8B on responses and filler never seen in training." />

<a href="code"><img src="assets/link-code.svg" width="100%" alt="Code: code/ and runpod/, which reproduce every number and figure" /></a>
<a href="https://johansv.netlify.app"><img src="assets/link-web.svg" width="100%" alt="Website: johansv.netlify.app" /></a>
<a href="mailto:johan.varughesee@gmail.com"><img src="assets/link-mail.svg" width="100%" alt="Email: johan.varughesee@gmail.com" /></a>

---

### In brief

A pairwise judge that reads responses *x* and *y* in order (*x*, *y*) returns a verdict distribution
*p*<sub>*xy*</sub>. Swapping the order and mirroring A and B gives *p̄*<sub>*yx*</sub>. A judge is
**position-free** when the two always coincide. The paper's central object is their average,

> *q*<sub>*xy*</sub> = ½ ( *p*<sub>*xy*</sub> + *p̄*<sub>*yx*</sub> ),

which is the unique Kullback–Leibler projection of the judge onto position-free judges
(Proposition 4). Judging both orders computes *q* at twice the inference cost. **Look Both Ways**
trains the judge, through a LoRA adapter and with no preference labels, to produce *q* from a single
presentation. **SwapBench** measures what is being removed: each of 143 MT-Bench stimuli is judged
in a 2×2 length composition and both orders with exact next-token verdict probabilities, separating
dependence on the pair's total length from dependence on the length gap.

| Result | Evidence |
|---|---|
| Position bias is pair-specific, and a correction of a fixed judge's output cannot remove it | Theorem 1, Proposition 2; 7 open judges; 119,813 frontier verdicts |
| Position bias grows with the total length of the pair in 6 of 7 open judges | SwapBench, filler padding; confirmed by content-preserving restatement in 2 of 5 |
| LBW cuts the per-pair position effect by 50%, 37% and 92% on 1,000 held-out pairs | Llama-3.1-8B, Qwen2.5-7B, Mistral-7B; 3 training seeds each for Llama and Qwen |
| One LBW call agrees with human experts as often as two-order judging | 899 MT-Bench pairs with expert votes; all three judges |
| LBW beats output calibration on every judge, and is strongest where order matters most | Mistral-7B: +7.7 accuracy points over one call, +3.4 over calibration |
| The reduction transfers to unseen padding and an unseen judging prompt | Restatement padding; a second prompt keeps a 38% reduction |

### Reproducing the results

Every table, figure and number is generated from the files in `results/` and `data/` on a CPU.

```bash
pip install -r requirements.txt

python code/make_paper_tables.py        # LaTeX tables and 429 number macros -> papers/shared/tables/
python code/make_paper_figures.py       # all figures (PDF)                 -> papers/shared/figures/
python assets/make_readme_assets.py     # the panels of this README, from the same macros
```

The analyses behind the results files run from the released verdicts:

```bash
python code/composition_analysis.py     # SwapBench profiles           -> results/composition.json
python code/restate_compare.py          # restatement padding          -> results/restate.json
python code/v3_analysis.py              # held-out, expert, seeds, prompt -> results/v3.json
python code/fetch_arenahard.py && python code/ah_analysis.py   # frontier judges (downloads Arena-Hard)
```

Bootstrap intervals use fixed seeds. The released `results/*.json` files are the reference values.

### Running SwapBench or Look Both Ways on another judge

Each GPU step runs on one 24 GB GPU. A full LBW student (teacher pass, training, evaluation) takes
20–50 minutes; SwapBench takes 3–5 minutes per judge.

```bash
# SwapBench profile of any Hugging Face chat model (exact verdict probabilities)
python runpod/judge_gpu.py <model> hf letter out/composition data/composition_stimuli.jsonl

# Look Both Ways: label-free training on 2,000 unlabeled pairs, evaluation on 1,000 held-out pairs
S3D_SEED=0 S3D_TEACHER_CACHE=out/teacher.json python runpod/s3d.py <model> out/lbw 2000 1000 1

# The student on held-out pairs and on MT-Bench expert votes
python runpod/v3_eval.py <model> lbw out/eval data/mt_human_pairs.jsonl 1000 out/lbw/adapter

# The student on SwapBench
ADAPTER=out/lbw/adapter JUDGE_TAG=LBW- python runpod/judge_gpu.py <model> hf letter out/composition data/composition_stimuli.jsonl
```

`runpod/run_v3.sh` is the job queue used for the paper; it checks the GPU, pins package versions,
packs results after every step, and stops the machine at a cost cap.

### Repository

| Path | Contents |
|---|---|
| `code/` | Analyses, frontier-judge study, and generators for every table, figure and number |
| `runpod/` | GPU jobs: exact-probability judge, LBW training, evaluation, attention analysis, restatement generator, job queues |
| `data/` | SwapBench stimuli (filler and restatement), verdict distributions, MT-Bench expert pairs, GPU outputs |
| `results/` | Every reported number, as JSON |
| `assets/` | README panels and `make_readme_assets.py`, which regenerates them from the results |

### Data

The repository includes the SwapBench stimuli and every verdict distribution behind the paper. Four
kinds of file are left out for size and can be regenerated or downloaded:

- Arena-Hard judgments of the frontier judges: `python code/fetch_arenahard.py`
  (from `lmarena-ai/arena-hard-auto` on Hugging Face).
- MT-Bench GPT-4 judgments (`gpt-4_pair.jsonl`, `gpt-4_single.jsonl`): the `lmsys/mt-bench`
  release. The expert votes used here are included as `data/mtbench/human.parquet` and
  `data/mt_human_pairs.jsonl`.
- LBW adapters (40–55 MB each): retrained with `runpod/s3d.py` as above.
- Archives of complete GPU runs.

### Relation to the earlier manuscript

This repository previously held the code for *Do LLM-Judge Biases Compose? A Label-Free,
Scale-Aware Test for Position–Length Interaction*; it remains in the git history up to commit
`ddfd27b`. That work
asked whether position and length bias add. The present work replaces the question with what
position bias is a property of. The swap decomposition generalises its tie-coding result
(Proposition 1). SwapBench replaces its 12-stimulus pilot with 143 stimuli, exact verdict
probabilities and a content-preserving control. Look Both Ways turns the measurement into a remedy.

### Citation

```bibtex
@misc{varughese2026lookbothways,
  title  = {Look Both Ways: Measuring and Removing Pair-Specific Position Bias
            in {LLM} Judges},
  author = {Varughese, Johan S.},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/jo-sh-varughese/Toward-Interaction-Aware-Bias-Correction-in-LLM-as-a-Judge-Evaluation}
}
```

Released under the MIT License. MT-Bench, Arena-Hard-Auto and UltraFeedback data remain under
their original licences.
