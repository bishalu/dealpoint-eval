# dealpoint-eval

[![CI](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml)

An AI agent that reviews merger agreements, the contracts by which one company buys another. It answers a lawyer's
question about a 50,000-word agreement and quotes the clause that proves the answer.

## Results

The agent was tested on 143 new cases with Claude Haiku 5.5. An experienced lawyer checked the answer key. An answer counts
only if it is right, its quotes are word for word in the agreement, and at least one comes from the right clause.

<!-- BEGIN FINAL -->
|  | Correct | Tokens in | Tokens out | List price per question |
|---|---|---|---|---|
| **The agent** | 123 of 143 (86%) | 56,313 | 6,069 | $0.0087 |
| Whole agreement, no search | 119 of 143 (83%) | 110,484 | 1,203 | $0.0429 |
| One search | 105 of 143 (73%) | 4,792 | 1,094 | $0.0010 |
<!-- END FINAL -->

- The agent got 18 more right than one search with the same model.
- Reading the whole agreement was about as accurate. This test found no evidence that the agent is needed to be accurate on
  documents of this size. The agent costs less on agreements over 100,000 tokens and about the same on shorter ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/score-and-price-dark.svg">
  <img src="docs/images/score-and-price-light.svg" alt="Correct answers against list price per question for the eight versions. The agent that weighs every answer has the most correct answers, 123, at $0.0087. The whole agreement has 119 at $0.0429, and one search has 105 at $0.0010.">
</picture>

The plan was [published before the test ran](https://github.com/bishalu/dealpoint-eval/commit/66a713b632a626213bff31f62b7b0f755f586411),
and every answer is saved in this repository. [The evaluation in detail](docs/evaluation.md) covers all eight versions, the
method and the limits.

## Example

> **Question:** Does "Knowledge" cover only what people actually knew, or also what they should have known?
>
> **Clause found, Section 9.13:** "'knowledge' means the actual knowledge, *after reasonable investigation*, of …"
>
> **Answer:** Also what they should have known. The lawyers gave the same answer.

The agent's first draft was wrong. It corrected itself when it compared the wording for each possible answer.

## How it works

```mermaid
flowchart LR
    Q[Question] --> S{Next step?}
    S -->|"search, open a section,<br/>or look up a definition<br/>(at most 8 times)"| T[Tool]
    T --> S
    S -->|read enough| D[Draft an answer]
    D --> W[List the wording for and<br/>against every answer]
    W --> A[Answer with quotes]
    A --> C{Usable, and every quote<br/>in the agreement?}
    C -->|no: say what is wrong| A
    C -->|yes| E[Done]
```

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) graph in [`graph.py`](dealpoint/agent/graph.py).
Search combines meaning (Qdrant) and keywords (BM25). Plain Python code checks every quote against the agreement.

## Run it

Install [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). These commands are free and need no key:

```bash
git clone https://github.com/bishalu/dealpoint-eval
cd dealpoint-eval
just final-report test   # recompute the results from the saved answers
just test                # run the offline tests
```

To ask the agent a question, sign in to the [`claude` command line tool](https://code.claude.com/docs). One question uses
about one cent of your plan at list price.

```bash
just data                # download the agreements and build the questions
just index               # build the search index, takes several minutes
just agent --case contract_0__q05 --arm E --model claude-haiku-5-5
```

`just --list` shows every command and marks the ones that cost money.

## More

- [The evaluation in detail](docs/evaluation.md)
- [How answers are scored](docs/scoring.md)
- [Earlier results on other models](docs/results-earlier.md)

The code is under the [MIT license](LICENSE). The agreements and labels come from
[MAUD](https://zenodo.org/records/7500064) by The Atticus Project, under CC BY 4.0 ([details](NOTICE.md)).
