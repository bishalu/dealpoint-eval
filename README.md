# dealpoint-eval

[![CI](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml)

Can an AI agent read a 50,000-word merger agreement, answer a lawyer's question about it, and quote the clause that
proves the answer? This project builds that agent in four versions and scores them against answers and passages that experienced
lawyers have checked.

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
the answer.

## Results

<!-- BEGIN FINAL -->
| Version | Correct and fully cited | Share | 95% interval | Tokens in | Tokens out | List price per question |
|---|---|---|---|---|---|---|
| Agent that weighs every answer † | 123 of 143 | 86% | 81% to 91% | 56,313 | 6,069 | $0.0087 |
| Whole agreement, no search † | 119 of 143 | 83% | 77% to 88% | 110,484 | 1,203 | $0.0429 |
| Agent that always finishes † | 117 of 143 | 82% | 76% to 88% | 34,627 | 2,211 | $0.0046 |
| Agent, better search and a written procedure | 117 of 143 | 82% | 75% to 88% | 36,209 | 2,287 | $0.0048 |
| Agent, better search | 109 of 143 | 76% | 69% to 83% | 30,830 | 2,047 | $0.0041 |
| Agent | 109 of 143 | 76% | 70% to 82% | 35,803 | 2,130 | $0.0046 |
| One search † | 105 of 143 | 73% | 66% to 80% | 4,792 | 1,094 | $0.0010 |
| One search, prepared text | 84 of 143 | 59% | 51% to 66% | 4,688 | 1,064 | $0.0010 |

† Gets short notes on the question: where the answer usually stands, and what it is easily confused with. The interval comes from drawing the 15 agreements again at random. Tokens and price are averages per question over all 197 cases that were run, with nothing cached. Nobody was billed these prices.
<!-- END FINAL -->

Results of earlier runs, on other models and with other settings, are in [docs/results-earlier.md](docs/results-earlier.md).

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

- **Version A has a head start.** Its search text was prepared with the answer choices known, so it shows what one good search can do, not what
  a model manages alone.
- **Not comparable to published MAUD scores.** There, the model is given the passage. Here, it has to find it.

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
