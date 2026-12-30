# dealpoint-eval

[![CI](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml)

Can an AI agent read a 50,000-word merger agreement, answer a lawyer's question about it, and quote the clause that
proves the answer? This project builds that agent in four versions and scores them against answers and passages that experienced
lawyers have checked.

**So far, no version is measurably better than the simplest one.** On 24 hard questions, one search followed by one
answer got 13 right. The versions that can search repeatedly, open sections and look up definitions got 9 to 12. With so
few questions, those gaps could be chance. The simplest version also has help: its search text was prepared in advance
for each question, with the answer choices known, while the others write their own. [Results](#results) has the details.

## An example

> **Question, in plain words:** Does the agreement's definition of "Knowledge" cover only what people actually knew, or
> also what they should have known?
>
> **Agent (version D):** Actual knowledge.
>
> **Quote, Section 1.1:** "'Knowledge' of the Company, with respect to any matter in question, means the actual knowledge
> of the Company's Chief Executive Officer; Chief Financial Officer and Chief Legal Officer."

The dataset has the same answer, and the quote is in the agreement word for word and overlaps the marked passage. So this
counts as correct (case `contract_128__q05`).

## How an answer is scored

An answer is correct only if all three are true:

1. It matches the dataset's answer.
2. Every quote appears in the agreement, word for word.
3. At least one quote comes from the passage marked as the source of that answer.

A right answer with a wrong citation scores zero, because a lawyer could not use it. A question the agent did not finish
counts as a miss. Code checks all of this, not another AI model. [docs/scoring.md](docs/scoring.md) has the exact rule and
its limits.

The answers come from [MAUD](https://zenodo.org/records/7500064), a public dataset by The Atticus Project covering 152
merger agreements. Trained law students labelled it and an experienced lawyer checked each label
([the paper](https://arxiv.org/abs/2301.00876)). These are what "the lawyers' answer" and "the lawyers' passage" mean below.

## The four versions

```mermaid
flowchart LR
    Q[Question] --> A1
    subgraph A [Version A]
        A1[One search] --> A2[Answer with quotes]
    end
    Q --> B1
    subgraph BCD [Versions B, C and D]
        B1[Model chooses a step] --> T[Search, open a section,<br/>or look up a definition]
        T -->|up to 8 times| B1
        B1 --> B2[Answer with quotes]
    end
    A2 --> S[Scoring code]
    B2 --> S
    L[Lawyer-checked answers<br/>and passages] --> S
```

| Version | What it does |
|---|---|
| A | One search by meaning, with search text prepared in advance for that question, then one answer |
| B | An agent that writes its own searches, with three tools and at most eight tool calls |
| C | B, with keyword search added to search by meaning |
| D | C, with a [written review procedure](skills/ma-deal-point-review/SKILL.md) to follow |

A version may also say that the agreement has no answer. Thirty extra cases test that, by deleting the clause that holds
the answer. The results below use at most six of them.

## Results

<!-- BEGIN RESULTS -->
Correct means the right answer, with every quote found word for word in the agreement and at least one quote from the lawyers' passage. A case that a version did not finish is a miss ([the full rule](docs/scoring.md)).

| version | correct | 95% interval | wrong answer | finished | abstained when the clause was deleted | cost per case |
|---|---|---|---|---|---|---|
| A on glm-5.3-flash | 13 of 24 | 33% to 80% | 17% | 75% | 1 of 6 | $0.0010 |
| B on glm-5.3-flash | 9 of 24 | 22% to 52% | 25% | 71% | 0 of 6 | $0.0024 |
| C on glm-5.3-flash | 12 of 24 | 35% to 68% | 29% | 88% | 1 of 6 | $0.0024 |
| D on glm-5.3-flash | 11 of 24 | 25% to 74% | 17% | 75% | 1 of 6 | $0.0028 |
| A on claude-haiku-4.5 | 5 of 12 | 19% to 78% | 42% | 100% | 3 of 4 | $0.0034 |
| D on claude-haiku-4.5 | 5 of 12 | 11% to 64% | 25% | 67% | 0 of 4 | $0.0458 |

Comparing versions on the same model: no difference is distinguishable from chance (smallest p = 0.29, exact McNemar test). The 24 cases come from 11 agreements, were picked because the most common answer to them is wrong, and were also used to find faults in the runner, so they are neither typical nor an untouched test. The rows with 12 cases cover half of them, so compare those only with each other. All outcomes and tests are in [data/reports/four_arm.md](data/reports/four_arm.md).
<!-- END RESULTS -->

### Changing the model

<!-- BEGIN PARETO -->
Version D with only the model changed, scored by [the same rule](docs/scoring.md). Comparing every pair: no difference is distinguishable from chance (smallest p = 0.11, exact McNemar test). For 1 of the 10 pairs, the bootstrap interval alone leaves out zero. Details are in [data/reports/pareto.md](data/reports/pareto.md).

| model | correct | 95% interval | on the 12 cases all ran | finished | cost per case |
|---|---|---|---|---|---|
| z-ai/glm-5.3-flash | 11 of 24 | 25% to 74% | 5 of 12 | 75% | $0.0028 |
| anthropic/claude-haiku-4.5 | 5 of 12 | 11% to 64% | 5 of 12 | 67% | $0.0458 |
| deepseek/deepseek-v4-flash | 8 of 24 | 11% to 56% | 4 of 12 | 58% | $0.0023 |
| qwen/qwen3.7-flash | 6 of 24 | 9% to 43% | 3 of 12 | 46% | $0.0011 |
| google/gemini-3.1-flash-lite | 12 of 24 | 34% to 71% | 6 of 12 | 88% | $0.0055 |
<!-- END PARETO -->

### Finding the right passage

This table shows how often the lawyers' passage was among the first five search results, on 58 development questions.

| Search method | Search text prepared in advance for each question | The dataset's own label for the question |
|---|---|---|
| By meaning | 81% | 28% |
| By keyword | 86% | 33% |
| Both combined (used in C and D) | 91% | 28% |

The wording of the search matters more than the method. The 91% depends on prepared search text, and the combined
method was chosen on these same questions, so expect less on new ones.
[data/reports/tournament.md](data/reports/tournament.md) also covers reranking and searching with several queries.

## Limits

- **Few questions.** The comparison uses 24 of the 167 test questions, from 11 agreements. Only a large difference could
  show.
- **Hard questions.** They were picked because the most common answer to them is wrong, so scores on ordinary questions
  may differ.
- **Version A has a head start.** Its search text was prepared with the answer choices known, so it shows what one good search can do, not what
  a model manages alone.
- **Not an untouched test.** The same questions were used to find faults in the code that runs the agent. The other 143
  have not been run.
- **Not comparable to published MAUD scores.** There, the model is given the passage. Here, it has to find it.
- **AI judges are not used for the scores above.** Three models also graded a sample
  ([data/reports/judges.md](data/reports/judges.md)). No human has checked those grades yet.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). uv installs Python 3.12 or later and the
packages the first time you run a command. CI runs the tests on Linux and macOS.

```bash
git clone https://github.com/bishalu/dealpoint-eval
cd dealpoint-eval
```

These commands are free and need no key:

```bash
just test          # the offline tests
just data          # download MAUD and build the questions
just index         # build the search index; takes several minutes
just tournament    # measure the search methods
just report        # rebuild the comparison from the saved runs
```

To run the agent, copy `.env.sample` to `.env`, add an [OpenRouter](https://openrouter.ai/) key and set a spending cap.
The cap covers everything in the spending ledger, which starts at $3.71.

```bash
just eval D z-ai/glm-5.3-flash dev --limit 5
```

Each question is saved as it finishes, so repeating the command after an interruption runs only the rest. The cap is
checked before every question. `just --list` shows every command and marks the ones that cost money.

## Where things are

| Folder | Contents |
|---|---|
| `dealpoint/` | The code: `data/` and `corpus/` prepare and search agreements, `agent/` answers, `eval/` scores and reports |
| `data/eval/` | The questions, with the lawyers' answers and passages |
| `data/results/` | Every saved answer, and the spending ledger |
| `data/reports/` | Full reports, starting with [four_arm.md](data/reports/four_arm.md) |
| `skills/` | The review procedure that version D follows |
| `docs/`, `specs/` | The scoring rule, and the project's plans and notes |

## License

The code is under the [MIT license](LICENSE). The text and labels in `data/` come from MAUD and stay under CC BY 4.0.
[NOTICE.md](NOTICE.md) has the details.
