# Gemma4 optimizer pilot — October 17, 2026

**Keep the base prompt as default. This pilot did not establish an accuracy
benefit from optimization.** GEPA and EvoPrompt-lite selected the base;
AdaEvolve's higher source-selection score did not transfer to held-out data.

## Results

| Method | Source selection | Source confirmation | Final source | Amazon | Tweets | Mean OOD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 63/64 | 61/64 | 63/64 | 92/96 | 90/96 | 94.79% |
| Official GEPA | 63/64 | 61/64 | 63/64 | 92/96 | 90/96 | 94.79% |
| Repository EvoPrompt-lite | 63/64 | 61/64 | 63/64 | 92/96 | 90/96 | 94.79% |
| AdaEvolve prompt adapter | 64/64 | 61/64 | 61/64 | 92/96 | 89/96 | 94.27% |

Every final output was valid. GEPA and EvoPrompt-lite selected exactly the base
instruction, so their repeated rows share predictions and are not independent
replications. Accuracy and macro-F1 are saved in [summary.json](summary.json).

AdaEvolve lost one net correct target example out of 192: it fixed one Amazon
error, introduced one Amazon error, and introduced one tweet error. Its mean
OOD change was **-0.52 percentage points**, with a stratified paired bootstrap
95% interval of **[-2.60, +1.04] points**. This interval is exploratory,
conditional on one search seed, and not corrected for multiple comparisons.
It does not establish a reliable decline or a general optimizer ranking.

## Selection optimism and data isolation

AdaEvolve gained one source-selection example, but its independent confirmation
score matched the base: two errors fixed and two introduced, both 61/64.
It introduced two additional errors on final source data. This pattern is
consistent with selection overfitting; the small sample cannot establish its
extent. Rejected GEPA/EvoPrompt candidates were not tested on held-out data,
so their generalization cannot be inferred from the selected base's results.

Search used source training/selection only. All three choices were frozen before
confirmation or final inference; confirmation was diagnostic and never changed
the choices. The protocol used 448 balanced examples: 64 each for source
training, selection, confirmation and final, plus 96 each for Amazon and tweets.
Source examples came from SST-2's official training pool, with at least 12 words,
because earlier pilots exposed much of official validation. Amazon inputs were
truncated to 500 characters; neutral tweets were excluded.

The builder excluded 2,566 recoverable prior normalized texts and all shared
contiguous eight-word spans, including overlap across current splits. No selected
instruction shared an eight-word span with current source training/selection
texts. These checks cannot guarantee semantic or sentence-family independence,
or absence from model pretraining. Older pilots use different samples; their
percentages are not before/after comparisons with this experiment.

## Search cost and observed behavior

| Method | Complete candidates, including base | Distinct evaluations | Proposals | Logical input + output tokens |
| --- | ---: | ---: | ---: | ---: |
| GEPA | 8 | 709 | 11 | 267,445 |
| EvoPrompt-lite | 4 | 320 | 24 | 26,976 |
| AdaEvolve adapter | 11 | 768 | 10 | 102,763 |

Every method had the same ceiling of 768 distinct prompt/example evaluations and
24 proposals, including any meta-guidance. Common base training and selection
scores count against each method. Classification used temperature 0, seed 12345
and a 16-token output cap; proposals used temperature 0.7 and a 2,048-token cap.
Full selection accuracy determined the winner, then base preference, shorter
instruction, and earliest candidate broke ties. Search seed was 0 for each method.

GEPA stopped with insufficient remaining allowance for its next reserved round.
EvoPrompt-lite exhausted its proposal limit after producing only three distinct
new candidates; repeated proposals consumed proposal calls but reused scores.
AdaEvolve used all 768 evaluations and found its winning prompt at iteration 8.
It exercised exploration, exploitation and balanced sampling across two islands.
Its ten iterations did not trigger meta-guidance, migration (interval 15), or
island spawning (cooldown 30). Therefore this run does not measure those features'
benefits. The offline tests separately exercise the meta-guidance path.

The AdaEvolve winner has 113 words versus the base's 11. Mean input tokens over
the 256 final examples rose from **80.75 to 206.75**, a **2.56x** increase. There
was no observed accuracy benefit to offset that added inference input.

The full live pilot used **2,226 attempts**, **zero failures**, and **256 exact
cache hits**, below the persistent 4,000-attempt limit. Returned usage was
460,616 input + 11,318 output = **471,934 tokens**. Logical search costs include
cached baseline evaluations; physical usage counts actual successful requests.
Cache reuse, execution order and provider load prevent causal latency or
dollar-cost conclusions.

## Implementation and verification

The implementation is in [evolution_methods.py](../../tools/prompt_bench/evolution_methods.py)
and [evolution_pilot.py](../../tools/prompt_bench/evolution_pilot.py).
GEPA uses official version 0.1.4 with Pareto selection, reflection and merging
enabled. EvoPrompt uses the repository's existing population-four, mutation and
crossover implementation, explicitly named **EvoPrompt-lite**, not the paper's
reference GA/DE implementation.

The AdaEvolve adapter uses actual SkyDiscover database/archive, adaptive
scheduling, context-builder and paradigm-generator components from
[pinned upstream revision 0d932b6](https://github.com/skydiscover-ai/skydiscover/tree/0d932b690670a7e544388ad362e9876c8bd256a0).
A custom loop adapts them to sentiment instructions and routes every request
through the capped transport. It does not execute generated code or reproduce
the paper's full program-discovery controller. The version, dependency source,
templates, executing code and split hashes are frozen in [protocol.json](protocol.json).
The API request model was `gemma4:31b-cloud`; responses reported `gemma4:31b`.

**135 offline checks passed**, including 12 new checks using the actual search
implementations with a simulated backend and forbidden network access. Coverage
includes repeatability, non-base improvement selection, budgets, source isolation,
overlap rejection, freeze tampering, partial candidates, resume and cache misses.
The existing DSPy integration passed in its separate pinned environment.

The cache-only audit reconstructed all three searches and all 640 distinct
held-out prediction rows, checked frozen choices and reports, and verified the
persistent cap. It made **zero new model requests**. See
[verification.json](verification.json), [offline_tests.json](offline_tests.json),
[diagnostics.json](diagnostics.json), and [execution.json](execution.json).
The diagnostics are post-hoc descriptions, not additional selection rules.

Reproduction commands and dependency setup are in the
[benchmark README](../../tools/prompt_bench/README.md).
Further research should use fresh data and additional seeds before drawing
general conclusions; the approved pilot is complete.
