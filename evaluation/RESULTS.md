# Baseline and v2 evaluation

One generation per version for each of 8 companies. Baseline uses zero-shot prompting. V2 uses two examples from `few_shot_prompt.json`. The judge reviewed anonymous A/B summaries against the source record and expected facts.

| Measure | Baseline | V2 |
| --- | ---: | ---: |
| Mean words | 126.9 | 59.8 |
| Summaries flagged for serious errors | 4/8 | 3/8 |
| Key facts covered | 24/25 | 24/25 |
| Judge wins | 1 | 6 |

Ties: 1. Error flags and coverage scores need source review to confirm them.

| Company | Judge preference |
| --- | --- |
| SYN-000282 | v2 |
| SYN-000302 | v2 |
| SYN-001253 | v2 |
| SYN-000148 | v2 |
| SYN-000217 | baseline |
| SYN-000545 | v2 |
| SYN-001389 | tie |
| SYN-001829 | v2 |

The [experiment file](experiment.json) contains the prompts, summaries, judge evidence and input fingerprints. All saved judge inputs and scores were checked when this report was written.
