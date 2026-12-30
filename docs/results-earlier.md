# Results of the earlier runs

These are the runs saved up to September 2026, before the [final test](../data/reports/final.md). They cover the first four versions, A to D, on 24 hard questions, and version D on five models.

**Do not compare them with the final test.** They were made with other models and other settings, called harness 1 in the code. The most common answer was listed first among the allowed answers, which can lead a model to it, and every passage was cut at 1,500 characters. The final test draws the order for each case and shows the passages that a search finds whole. The code refuses to compare runs from the two.

No version was measurably better than the simplest one. On the 24 questions, one search followed by one answer got 13 right. The versions that can search repeatedly, open sections and look up definitions got 9 to 12. With so few questions, those gaps could be chance. The simplest version also had help: its search text was prepared in advance for each question, with the answer choices known, while the others wrote their own.

## The four versions

<!-- BEGIN RESULTS -->
Correct means the right answer, with every quote found word for word in the agreement and at least one quote from the lawyers' passage. A case that a version did not finish is a miss ([the full rule](scoring.md)).

| version | correct | 95% interval | wrong answer | finished | abstained when the clause was deleted | cost per case |
|---|---|---|---|---|---|---|
| A on glm-5.3-flash | 13 of 24 | 33% to 80% | 17% | 75% | 1 of 6 | $0.0010 |
| B on glm-5.3-flash | 9 of 24 | 22% to 52% | 25% | 71% | 0 of 6 | $0.0024 |
| C on glm-5.3-flash | 12 of 24 | 35% to 68% | 29% | 88% | 1 of 6 | $0.0024 |
| D on glm-5.3-flash | 11 of 24 | 25% to 74% | 17% | 75% | 1 of 6 | $0.0028 |
| A on claude-haiku-4.5 | 5 of 12 | 19% to 78% | 42% | 100% | 3 of 4 | $0.0034 |
| D on claude-haiku-4.5 | 5 of 12 | 11% to 64% | 25% | 67% | 0 of 4 | $0.0458 |

Comparing versions on the same model: no difference is distinguishable from chance (smallest p = 0.29, exact McNemar test). The 24 cases come from 11 agreements, were picked because the most common answer to them is wrong, and were also used to find faults in the runner, so they are neither typical nor an untouched test. The rows with 12 cases cover half of them, so compare those only with each other. All outcomes and tests are in [data/reports/four_arm.md](../data/reports/four_arm.md).
<!-- END RESULTS -->

## Changing the model

<!-- BEGIN PARETO -->
Version D with only the model changed, scored by [the same rule](scoring.md). Comparing every pair: no difference is distinguishable from chance (smallest p = 0.11, exact McNemar test). For 1 of the 10 pairs, the bootstrap interval alone leaves out zero. Details are in [data/reports/pareto.md](../data/reports/pareto.md).

| model | correct | 95% interval | on the 12 cases all ran | finished | cost per case |
|---|---|---|---|---|---|
| z-ai/glm-5.3-flash | 11 of 24 | 25% to 74% | 5 of 12 | 75% | $0.0028 |
| anthropic/claude-haiku-4.5 | 5 of 12 | 11% to 64% | 5 of 12 | 67% | $0.0458 |
| deepseek/deepseek-v4-flash | 8 of 24 | 11% to 56% | 4 of 12 | 58% | $0.0023 |
| qwen/qwen3.7-flash | 6 of 24 | 9% to 43% | 3 of 12 | 46% | $0.0011 |
| google/gemini-3.1-flash-lite | 12 of 24 | 34% to 71% | 6 of 12 | 88% | $0.0055 |
<!-- END PARETO -->

## Limits

- **Few questions.** The comparison uses 24 of the 167 test questions, from 11 agreements. Only a large difference could show.
- **Hard questions.** They were picked because the most common answer to them is wrong, so scores on ordinary questions may differ.
- **Not an untouched test.** The same questions were used to find faults in the code that runs the agent.
- **AI judges are not used for the scores above.** Three models also graded a sample ([data/reports/judges.md](../data/reports/judges.md)). No human has checked those grades yet.
