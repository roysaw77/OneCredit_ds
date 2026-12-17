# Company summary case study

## What a good summary is for this team, and why

A reviewer should quickly see what warrants a closer look. Accuracy comes first because a tenfold error in a claim can change that decision. Coverage comes next because an old audit warning without the latest opinion can mislead. I use 120 words as a reading target.

![Summary criteria](docs/images/good-summary.jpg)

## What you built

![Company summary workflow](docs/images/system-framework.png)

Python reads a company record by registration number and sends it to **Nemotron 3.5 Super VL** through NVIDIA NIM. The viewer shows the saved Markdown summary beside the source record.

- **[Baseline](prompts/baseline.txt) (zero-shot)** tests what the model selects with broad instructions, a 120-word target and up to four bullets.
- **V2 (few-shot)** tests whether tighter priorities keep the briefing short. It limits financial metrics to two, prioritizes pending claims and judgments, and allows up to three labeled bullets for financials, litigation and ownership.

V2 also includes [two examples](prompts/v2.json) outside the test sample (`SYN-000029`, `SYN-000286`). Since the instructions changed too, the comparison cannot isolate the effect of examples. Both versions used temperature 0.2, a 4,096-token limit and thinking disabled.

## How you know whether it's good

I chose [eight companies](evaluation/sample.json) to cover routine records, missing years, cash flow changes, audit warnings and mixed court outcomes. Each version ran once per company.

![Nemotron 3.5 Lightning reviews anonymous A/B summaries. Python compares accuracy, then coverage, then clarity and records the result.](docs/images/judge-evaluation.svg)

Summaries over 120 words could score at most “usable” for clarity. The [judge prompt](prompts/judge.txt) defines the criteria. The [experiment file](evaluation/experiment.json) stores each review and score. The [generated report](evaluation/RESULTS.md) shows totals and winners by company.

| Measure | Baseline | V2 |
| --- | ---: | ---: |
| Mean words | 126.9 | 59.8 |
| Summaries the judge flagged for serious errors | 4/8 | 3/8 |
| Checklist coverage according to the judge | 24/25 | 24/25 |
| Checklist coverage after source review with Codex | 20/25 | 20/25 |
| Original judge wins (one tie) | 1 | 6 |

The separate source review below counted an item only if the summary correctly stated every required part of an accepted alternative. It did not change the automated scores.

| Version | Missed or incorrect items by company ID and [checklist letter](evaluation/sample.json) |
| --- | --- |
| Baseline | SYN-001253 B, SYN-000148 A, SYN-000217 C, SYN-001389 A and C |
| V2 | SYN-000148 B, SYN-000217 B, SYN-000545 D, SYN-001389 A, SYN-001829 B |

For `SYN-000217`, V2 kept the FY2023 disclaimer but omitted the FY2024 unqualified opinion. For `SYN-001389`, Baseline reported RM501,000 instead of RM50,100. V2 got the amount right but implied multiple pending winding-up petitions. Only one was pending.

## What you'd do next, and how you'd keep improving it

Check claims by case number, role, status and amount. Pair historical audit warnings with the latest opinion. Repeat both versions on unseen records and ask reviewers to time their decisions and log missed risks.

## Conclusion

I’d use **V2 for a first read with source checks**. It used 53% fewer words at equal reviewed coverage. Eight pairs and a judge from the generator’s model family give limited evidence about accuracy. The original wins and error flags remain unverified.

## Running the code

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). The saved run needs no API key.

```bash
uv run --locked python -m pipeline.evaluate --report-only
uv run --locked uvicorn app.main:app --port 8000
```

The first command verifies the scores and rebuilds the [report](evaluation/RESULTS.md) and [summaries](summaries/). Skip the second if Docker already runs the [viewer](http://localhost:8000). Select `SYN-000217` to compare Baseline and V2.

For live generation, copy [.env.example](.env.example) to `.env` and set `NVIDIA_API_KEY`. Keep the supplied model.

- **Full comparison** — `uv run --locked python -m pipeline.evaluate` resumes [experiment.json](evaluation/experiment.json). Move that file aside for a fresh run.
- **One company** — `uv run --locked python -m pipeline.generate SYN-000217 --version v2` updates the V2 viewer file only. Rebuilding the report restores the saved summaries.

I used OpenAI Codex to help write and run code, review both versions against the 25 checklist items, draft this report and draw the evaluation diagram.

[Original assessment and setup instructions](docs/assessment/README.md)
