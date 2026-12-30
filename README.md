# dealpoint-eval

[![CI](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/bishalu/dealpoint-eval/actions/workflows/ci.yml)

A merger agreement, the contract by which one company buys another, runs to about 50,000 words. When you ask an AI a
question about one, the answer may well be right, but you still have to find the clause before you can rely on it. This
agent brings the clause with it. It answers with exact quotes, so you can check it by reading a paragraph instead of the
whole contract.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/example-dark.svg">
  <img src="docs/images/example-light.svg" alt="The agent is asked whether Knowledge includes what people should have known. It finds the definition in section 9.13 of a 78,000-word agreement, drafts the answer no, weighs the wording for both answers, and changes to yes because of the words after reasonable investigation. The quote is in the agreement, and the lawyers gave the same answer.">
</picture>

*A real question from the test. The first draft said no, and three words in the clause changed the answer.*

## Does it work?

We ran it on 143 new cases, each with an answer checked by an experienced lawyer. The marking was strict: a right answer
with the wrong quote scored zero, because you couldn't use it. The model was Claude Haiku 5.5, a small one.

<!-- BEGIN FINAL -->
|  | Correct | Tokens in | Tokens out | List price per question |
|---|---|---|---|---|
| **The agent** | 123 of 143 (86%) | 56,313 | 6,069 | $0.0087 |
| Whole agreement, no search | 119 of 143 (83%) | 110,484 | 1,203 | $0.0429 |
| One search | 105 of 143 (73%) | 4,792 | 1,094 | $0.0010 |
<!-- END FINAL -->

The agent beat a single good search by 18 answers. The plainest approach came close behind. When the model just reads
the whole agreement, it is about as accurate, and this test found no evidence that the agent is needed to be accurate on
documents of this size. The agent helps with the bill, since it costs less on agreements over 100,000 tokens and about
the same on shorter ones.

You don't have to take our word for any of it. The plan was [published before the test
ran](https://github.com/bishalu/dealpoint-eval/commit/66a713b632a626213bff31f62b7b0f755f586411), every answer is saved
in this repository, and [the evaluation in detail](docs/evaluation.md) has all eight versions we tried, the method and
the limits.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/steps-dark.svg">
  <img src="docs/images/steps-light.svg" alt="Six steps in a row: question, search up to 8 times, draft, weigh the wording for and against every option, answer with exact quotes, and check that every quote is in the agreement. If a quote is not, the answer goes back to be corrected.">
</picture>

If you have ever reread your own email looking for typos and found none, you know the problem with checking your own
work: you see what you meant to write. So the agent isn't asked whether its draft is right. It has to list the wording
for and against every possible answer, and only then choose one.

The quotes aren't left to the model either. Plain Python code looks for each one in the agreement, and an answer with a
quote that isn't there goes back to be corrected. The steps are a [LangGraph](https://github.com/langchain-ai/langgraph)
graph in [`graph.py`](dealpoint/agent/graph.py), and the search combines meaning (Qdrant) with keywords (BM25).

## Run it

You can recompute the results above without a key or a model. Install [uv](https://docs.astral.sh/uv/) and
[just](https://just.systems/). Then run:

```bash
git clone https://github.com/bishalu/dealpoint-eval
cd dealpoint-eval
just final-report test   # recompute the results from the saved answers
just test                # run the offline tests
```

To ask the agent a question yourself, sign in to the [`claude` command line tool](https://code.claude.com/docs). One
question uses about one cent of your plan at list price.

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
