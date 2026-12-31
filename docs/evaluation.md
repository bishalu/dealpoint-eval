# The evaluation in detail

The [README](../README.md) has the short version. [The full report](../data/reports/final.md) has every comparison.

**What it found, on 143 new cases (12 questions about 15 agreements) with one small model, Claude Haiku 5.5:**

- **The agent beats one good search.** It got 123 right and one search got 105. That is 12.6 points more, with a 95%
  interval from 4.6 to 21.2.
- **It was not shown to be more accurate than reading everything.** The same model with the whole agreement in its prompt
  got 119, and a gap of 4 can be chance. This test found no evidence that the agent is needed to be accurate on documents
  of this size.
- **It can be cheaper, for long agreements.** A single question costs $0.0087 at list price, against $0.0429 for reading
  everything. Most of that gap comes from agreements over 100,000 tokens, where this model's price per token is five times
  higher. On the shorter ones it is $0.0092 against $0.0100.
- **It is bad at saying "that is not in here".** With the clause deleted from the agreement, it still gave an answer in
  23 of 30 cases, the most of any version. Reading everything did so in 15. Some of these cases may still be answerable:
  in 18 of the 23 it gave the lawyers' original answer, with quotes from the text that was left.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/score-and-price-dark.svg">
  <img src="images/score-and-price-light.svg" alt="Correct answers against list price per question for the eight versions. The agent that weighs every answer has the most correct answers, 123, at $0.0087. The whole agreement has 119 at $0.0429, and one search has 105 at $0.0010.">
</picture>

## Which design to use

| The work | Use |
|---|---|
| Single questions about long agreements | The agent. E1 costs about half as much as E, and E was not shown to be better |
| Agreements under 100,000 tokens, or many questions about one | Compare with the whole agreement in the prompt. It was about as accurate and may cost no more |
| Checking that something is *not* in an agreement | None of these alone. A lawyer has to confirm it |

At 86% correct, every answer needs a lawyer's check. The quote is there to make that quick.

## Results

An answer counts as correct only if it is the lawyers' answer, every quote is in the agreement word for word, and at least
one quote comes from the passage that the lawyers marked. A right answer with a wrong citation scores zero, because a lawyer
could not use it. An unfinished question is a miss. Code checks all of this, not another AI model
([the rule](scoring.md)).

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

| Id | Version | What it does |
|---|---|---|
| A1 | One search | One search with text that a model wrote, then one answer. The fair opponent: same model, same index, same notes |
| A | One search, prepared text | One search by meaning only, with text prepared from the allowed answers |
| B | Agent | Chooses its own steps, up to eight, and searches by meaning |
| C | Agent, better search | B, with keyword search added |
| D | Agent, better search and a written procedure | C, with a [review procedure](../skills/ma-deal-point-review/SKILL.md) and longer notes of its own |
| E1 | Agent that always finishes | C with short notes. It answers when its steps run out, and has to correct bad quotes |
| **E** | **Agent that weighs every answer** | E1, with the draft and the weighing |
| W | Whole agreement, no search | The full text and the question in one request |

- **Does weighing help?** Not shown. E got 6 more right than E1, which can be chance (p = 0.26), and costs nearly twice as
  much. E1 is the better buy if price matters.
- **How much of the lead is citations?** Part of it. Counting only the answer, it is 130 against 118 for one search. The
  agent has to correct a quote that is not in the agreement, and one search gets no such chance.
- **Is any agent better than one search?** No. B and C, which get no notes, got 109 against 105. That can be chance.
- **On the 24 hard questions from earlier runs,** which informed the design, E got 17, the same as one search. The whole
  agreement got 21. On all 167 questions, E and the whole agreement both got 140.

[The full report](../data/reports/final.md) has every comparison, the results per question and what each step gained or lost.

## Why you can check this

- **The plan came first.** The questions, the scoring rule, the wording of every possible result, the code and the prompts
  were [published](https://github.com/bishalu/dealpoint-eval/commit/66a713b632a626213bff31f62b7b0f755f586411) before the
  first test question ran. [docs/next-run.md](next-run.md) is that plan, with every later change listed.
- **It ran once.** The [results as they came out](https://github.com/bishalu/dealpoint-eval/commit/1454759) are their own
  commit. Tuning used 58 other questions from 5 other agreements, and
  [every round](../data/eval/tuning_rounds.json) is listed.
- **The answer key is independent.** It comes from [MAUD](https://zenodo.org/records/7500064), a public dataset of 152 merger
  agreements by The Atticus Project. Trained law students labelled it and an experienced lawyer checked each label
  ([the paper](https://arxiv.org/abs/2301.00876)).
- **Every answer is saved** in `data/results/`, and `just final-report test` recomputes the report from them, free and
  without a key.

## Limits

- **Small test.** 12 questions, 15 agreements, one model, one run. Another run would give slightly different numbers.
- **Not all new.** The 143 questions had never been run, but 12 of the 15 agreements were used in earlier runs, with other
  questions.
- **The model may have seen the answers.** MAUD has been public since January 2023. That can raise every score.
- **Prices assume single questions.** Many questions about one agreement, asked in a row, could reuse the stored agreement
  and make reading everything much cheaper. That was not measured.
- **The notes are not blind.** They were committed together with the first results on the 24 questions named above, so
  nothing proves that they were written without knowing those. The 143 had not been run.
- **A Claude subscription, not the API.** The calls went through the `claude` command line tool, which
  [adds a few lines of its own](what-the-tool-adds.md) to every prompt. Nobody was billed the list prices.
- **Not comparable to published MAUD scores.** There, the model is given the passage. Here, it has to find it.
- **Not legal advice.** One answer in seven is wrong or badly cited.
