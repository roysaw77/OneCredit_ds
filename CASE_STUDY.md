# Company summary case study

## What a good summary is for this team, and why

One summary turned a claim of RM50,100 into RM501,000. That extra zero could change which supplier the team investigates first. I put accuracy first, then check whether a warning has enough context. My target is 120 words for a quick first read.

![Summary criteria](docs/images/good-summary.jpg)

## What you built

![Company summary workflow](docs/images/system-framework.png)

Python looks up each company by registration number and sends its record to Nemotron 3.5 Super VL through NVIDIA NIM. The viewer shows the Markdown summary beside the record.

[Baseline](prompts/baseline.txt) gives the model up to four bullets, a 120-word target and no examples (zero-shot). I let it choose what mattered most.

For V2, I asked for one financial comparison with figures for both years. The prompt allows two metrics and three bullets covering financials, litigation and ownership. Pending claims and judgments take priority.

V2 also uses [two examples](prompts/v2.json) from outside the sample (`SYN-000029`, `SYN-000286`). I changed the instructions too, so I can't isolate the effect of few-shot prompting. Both runs used temperature 0.2, a 4,096-token limit and thinking disabled.

## How you know whether it's good

I ran both prompts once on each of [eight companies](evaluation/sample.json), from routine cases to records with missing years, cash flow changes, audit warnings and mixed court outcomes.

![Nemotron 3.5 Lightning reviews anonymous A/B summaries. Python compares accuracy, then coverage, then clarity and records the result.](docs/images/judge-evaluation.svg)

Nemotron 3.5 Lightning followed the [judge prompt](prompts/judge.txt) to review anonymous pairs. Summaries over 120 words could score at most "usable" for clarity. The [reviews](evaluation/experiment.json) explain the scores behind each [result](evaluation/RESULTS.md).

| Measure | Baseline | V2 |
| --- | ---: | ---: |
| Mean words | 126.9 | 59.8 |
| Summaries the judge flagged for serious errors | 4/8 | 3/8 |
| Checklist coverage according to the judge | 24/25 | 24/25 |
| Checklist coverage after source review with Codex | 20/25 | 20/25 |
| Original judge wins (one tie) | 1 | 6 |

The judge sometimes credited details the summary left out. A separate check with Codex required every part of one accepted answer to match the record. I kept the original scores for comparison.

| Version | Missed or incorrect items by company ID and [checklist letter](evaluation/sample.json) |
| --- | --- |
| Baseline | SYN-001253 B, SYN-000148 A, SYN-000217 C, SYN-001389 A and C |
| V2 | SYN-000148 B, SYN-000217 B, SYN-000545 D, SYN-001389 A, SYN-001829 B |

Baseline made the tenfold error on `SYN-001389`. V2 got the amount right but implied several winding-up petitions were pending. Only one was.

Eight pairs and a judge from the generator's model family give me little confidence in an accuracy ranking. The wins and error flags still need independent review.

## What you'd do next, and how you'd keep improving it

I'd use case numbers to verify the company's role, case status and claim amount. I'd also pair earlier audit warnings with the latest opinion. Then I'd repeat the comparison on new companies and ask reviewers to track decision time and missed risks.

## Conclusion

I'd start with V2 when screening several suppliers. It covered the same number of checklist items in 53% fewer words. For `SYN-000148`, it showed how much operating cash outflow grew, from RM136,351 in FY2022 to RM818,980 in FY2024. Baseline only said operating cash flow stayed negative.

When preparing questions for one supplier, I'd use Baseline for the broader context. It listed three years of losses for that same company. For `SYN-000217`, it included both the FY2023 audit disclaimer and the FY2024 unqualified opinion. V2 left out the later opinion. I'd check the original audit record before raising that concern with the supplier.

## Running the code

From the repository root, use [uv](https://docs.astral.sh/uv/) to review the saved run without an API key.

```bash
uv run --locked python -m pipeline.evaluate --report-only
uv run --locked uvicorn app.main:app --port 8000
```

The first command checks scores and rebuilds the [report](evaluation/RESULTS.md) and [summaries](summaries/). Skip the second if Docker already runs the [viewer](http://localhost:8000). Select `SYN-000217` to compare Baseline and V2.

For live generation, copy [.env.example](.env.example) to `.env` and set `NVIDIA_API_KEY`. Keep the supplied model.

To resume the comparison, run `uv run --locked python -m pipeline.evaluate`. Move [experiment.json](evaluation/experiment.json) aside first if you want a fresh run.

To update one company in the V2 viewer file, run `uv run --locked python -m pipeline.generate SYN-000217 --version v2`. Rebuilding the report restores the saved summaries.

I used OpenAI Codex for coding, testing, the 25-item review, drafting and the evaluation diagram. I edited the prose with Humanizer.

[Original assessment and setup instructions](docs/assessment/README.md)
