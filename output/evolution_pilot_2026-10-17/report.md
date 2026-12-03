# Gemma4 optimizer comparison

One search seed per method on the same fresh partition. GEPA is official 0.1.4; EvoPrompt is the repository EvoPrompt-lite, not reference GA/DE; AdaEvolve is a prompt adapter using pinned SkyDiscover search components and a custom budgeted loop.

Each search allows 768 distinct prompt/example evaluations and 24 proposals, including any AdaEvolve meta-guidance. Every method pays for common base training and selection scores. Shared classification cap 16; proposal cap 2048. Matching request caps does not match token costs.

Fresh source train/selection/confirmation/final sizes: 64/64/64/64. Final Amazon/tweets: 96 each. Source examples come from the SST-2 training pool, with at least 12 words. Previously logged normalized texts and shared eight-word spans are excluded. This cannot guarantee semantic independence, sentence-family separation or absence from pretraining.

All winners freeze before confirmation and final evaluation. Confirmation is diagnostic only; final targets never guide optimization. The base remains the default.

| Method | Source selection | Source confirmation | Final source | Amazon | Tweets | Mean OOD | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | baseline | 95.31% | 98.44% | 95.83% | 93.75% | 94.79% | 0 |
| gepa | 98.44% | 95.31% | 98.44% | 95.83% | 93.75% | 94.79% | 0 |
| evoprompt | 98.44% | 95.31% | 98.44% | 95.83% | 93.75% | 94.79% | 0 |
| adaevolve | 100.00% | 95.31% | 95.31% | 95.83% | 92.71% | 94.27% | 0 |

| Method | Complete candidates | Search evaluations | Proposals | Search tokens | OOD delta pp and paired 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| gepa | 8 | 709 | 11 | 267445 | +0.00 [+0.00, +0.00] |
| evoprompt | 4 | 320 | 24 | 26976 | +0.00 [+0.00, +0.00] |
| adaevolve | 11 | 768 | 10 | 102763 | -0.52 [-2.60, +1.04] |

Intervals are exploratory, conditional on one seed, and not adjusted for multiple comparisons. Identical prompts share predictions, not independent replications. Macro-F1 is in summary.json. Do not compare these percentages directly with older pilots using different samples. Short searches may never reach AdaEvolve migration/spawning thresholds. Cache reuse, execution order and provider load prevent latency or dollar-cost conclusions.

[AdaEvolve source](https://github.com/skydiscover-ai/skydiscover/tree/0d932b690670a7e544388ad362e9876c8bd256a0)
