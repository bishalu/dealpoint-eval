# Plan for the final comparison

Written on 2026-12-30, before any version was scored on Claude Haiku 5.5. Until then, that model had only been called to check that the connection works. Those checks included one development case each with versions A and C, and no test case.

This plan replaces an earlier draft for another model, `z-ai/glm-5.3-flash`. None of the runs in that draft was ever made. The draft is in this file's git history.

If the plan changes, the change and its reason are added under [Changes](#changes), and the text above it stays as it is.

## The question

Does an AI agent answer questions about merger agreements better than one simple search?

The agent is version E. It searches and reads, drafts an answer, lists the wording for and against every allowed answer, and then decides. If a quote is not in the agreement word for word, it has to correct it. Its opponent is version A1: one search, then one answer.

A second question follows from the first. Current models can read a whole agreement at once. Is an agent needed at all, or is it enough to give the model the full text?

## The versions

| Id | Name in the report | Search | After the search |
|---|---|---|---|
| A1 | One search | combined, with text that a model wrote | one answer |
| A | One search, prepared text | by meaning, with prepared text | one answer |
| B | Agent | by meaning, with its own text | one answer |
| C | Agent, better search | combined, with its own text | one answer |
| D | Agent, better search and a written procedure | combined, with its own text | one answer |
| E1 | Agent that always finishes | as C | an answer, and corrected quotes |
| E | Agent that weighs every answer | as C | a draft, the weighing, an answer, and corrected quotes |
| W | Whole agreement, no search | none | one answer |

"Combined" means search by meaning together with search by keyword.

A1 is meant to be a fair opponent for E. It searches the same index in the same way. A model writes its search text from what E also sees before its first search: the question, the dataset's label for it and the allowed answers. That text is written once per question, before any development run, and is not changed afterwards.

## What stays fixed

- **The model:** `claude-haiku-5-5`, through the `claude` command line tool, with one effort setting (how long it thinks) for all versions.
- **What the model sees:** the prompt of its version, and a few lines that the tool adds to every prompt. It gets no files, no settings and no tools of the command line tool.
- **The order of the allowed answers:** drawn for each case, and the same for every version. The dataset lists its most common answer first, and the earlier runs showed them in that order.
- **The limits:** eight tool calls, one repeat of an invalid answer, two corrections of quotes.
- The questions, the cases, the search index, the scoring rule and the text of the statements in the report.

## Steps

1. **Development run:** all eight versions on the 58 development cases. They come from 5 agreements that are not in the test.
2. **Tuning,** on those cases only, as described in the next section.
3. **A check:** if E does not have more correct answers than A1 on the development cases, the work stops, and the owner decides whether the test is run. If it is not, the development result is published as what it is.
4. **Freeze:** the code, prompts, queries, settings, version of the command line tool and report code are written down and published before the first test call.
5. **Test run,** once: 167 test cases and 30 cases whose clause was deleted, for all eight versions.
6. **Report:** `just final-report test`. It refuses rows made with other settings, and a run with cases missing.

## What may be tuned

Only on development cases, only before the freeze, and in at most three rounds:

- **Wording.** Each round reads the mistakes of A1 and W as well as those of E, and each of the three may get the same kind of change to its wording.
- **The effort setting,** once, for all versions together. It starts at `medium`, the model's default. The setting with the highest average score of A1, E and W is kept. How far E is ahead plays no part.
- **One weighing request per allowed answer** instead of one for all of them, only if the single request does not help.

[`data/eval/tuning_rounds.json`](../data/eval/tuning_rounds.json) lists what each round changed, why, and the score of every version after it. The report prints all of it.

## How it is judged

An answer is correct if it is the lawyers' answer, every quote is in the agreement word for word, and at least one quote is from the lawyers' passage. An unfinished case is a miss. [scoring.md](scoring.md) has the full rule.

**The deciding comparison is E against A1 on the 143 test cases that have never been run.** E is better only if p is below 0.05 in the exact McNemar test and the 95% interval lies above zero. If only one of the two holds, the result is "not distinguishable from chance". The mistakes on the other 24 test cases informed the design of E, so they do not decide.

**The second comparison is E against W on the same 143 cases,** by the same rule. Unless E is better, the README says in its opening that this test found no evidence that the agent is needed for documents of this size.

**Whether weighing helps** is judged only by E against E1, by the same rule. The report also shows which cases changed after the weighing, but a second look alone can change an answer.

All other pairs are only described. The sentences for "better", "not distinguishable" and "worse" were written before the test and are in [`final_report.py`](../dealpoint/eval/final_report.py). The result is published whichever it is.

These sets are reported separately:

| Cases | Why separately | Always giving the most common answer |
|---|---|---|
| The 143 never run | they decide | 77 right |
| All 167 test cases | the full test set | 77 right |
| The 24 used earlier | picked because the most common answer is wrong | 0 right |
| 30 with the clause deleted (6 used earlier, 24 not) | only saying that there is no answer is right | 0 right |

The most common answer comes without a quote. It is compared only with "right answer, citation ignored".

The report also gives, for each version, the calls per case and the list price per case. Nobody pays that price, because the runs use a subscription. It is shown with nothing cached, which is the fair comparison, and as run.

## How likely the test is to show a difference

The McNemar test looks only at the cases where exactly one version is correct. In the earlier runs, two versions differed on 25% to 33% of 24 hard cases. This is the chance of p below 0.05 with 143 cases (`python -m dealpoint.eval.power`):

| True gain | versions differ on 20% | versions differ on 25% | versions differ on 33% |
|---|---|---|---|
| 5 points | 20% | 17% | 15% |
| 8 points | 50% | 42% | 34% |
| 10 points | 72% | 62% | 50% |
| 12 points | 89% | 79% | 67% |
| 15 points | 99% | 95% | 87% |
| 20 points | 100% | 100% | 99% |

That treats every case as independent. But there are 9 or 10 cases per agreement, and cases of one agreement may be related. If they are related a little (a correlation of 0.06), 143 cases are worth about 95:

| True gain | versions differ on 20% | versions differ on 25% | versions differ on 33% |
|---|---|---|---|
| 5 points | 14% | 11% | 9% |
| 8 points | 34% | 27% | 21% |
| 10 points | 52% | 42% | 33% |
| 12 points | 71% | 59% | 46% |
| 15 points | 92% | 82% | 67% |
| 20 points | 100% | 99% | 92% |

So a true gain of 15 points would probably show, and a gain of 5 points probably would not. The real chances are a little lower than in the tables, because the interval has to agree as well. The 0.06 is an assumption, and the disagreement rates are from another model. Both are estimated again from the development run before the test.

## If a run is interrupted

- **The account's usage limit is reached.** The run stops. Unfinished cases get no row. The same command continues later, and finished cases are not run again. The report lists each pause, the cases that began again and the usage that was lost.
- **The model service fails** (a timeout, a dropped connection, a server error). The case is run again from the start, at most twice, by the same rule for every version. Its row keeps the reason and the cost of each failed attempt. After the third failure it counts as a miss.
- **The model gives an unusable answer.** That is a result. It is sent back once, as in every version, and the case is not run again.
- **The command line tool changes its version.** The run refuses to continue until the frozen version is back.

The report is made only when no case is left to run.

## Limits

- There are 12 questions and 15 agreements. The 143 cases have not been run, but they are not new material: all 12 questions and 12 of the 15 agreements were used in earlier runs, in other combinations.
- Each case is run once. The model may answer differently the next time, so part of any difference is noise.
- One model is tested. Whether the agent helps another model stays open.
- The dataset has been public since January 2023, so the model may know some answers from its training. That can raise every score. The 30 cases with the clause deleted show whether a version answers without it.
- A win would be a win for the whole design over one search and one answer. E also makes many more calls, and A1 does not get the same budget.
- The plain wording of the questions was written for this project, and so was version A's search text, with the allowed answers known.
- The notes that version D reads list the most common answer first for five of the 12 questions: q01, q02, q04, q06 and q10.
- The command line tool adds a few lines to every prompt, such as the date and the operating system.

## Changes

These were made on 2026-12-30, after the first two development rounds had started and before any test case was run. The scores of the first round were known: E 47, W 51, D 51 and A1 38 of 58.

1. **A1, E1, E and W get short notes on each question.** They say where the answer usually stands and what it is easily confused with. In the first round, version D had such notes, made fewer calls than E and scored higher. The notes come from D's, without the lines that name the allowed answers, and with the leaning wording taken out of q05 and q08. All four versions get the same ones, so E and its opponents still know the same. E1 now differs from C in its ending and in the notes. D's notes were committed together with the first results on 24 of the test cases, so nothing proves that they were written without knowing those. Those 24 cases do not decide.
2. **A1's search texts are written a second time.** E sees the notes before its first search, so the model that writes for A1 has to see them too. The first set is kept in [`model_queries_without_notes.json`](../data/eval/model_queries_without_notes.json).
3. **A rule for "close" is added to the comparison of E with W.** A missing difference does not show that two versions are equally good. E is called close to W only if the 95% interval leaves out that E is behind by 10 points or more. The limit is generous, because of the size of the test. If two equally good versions differ on 10% to 20% of the cases, 143 independent cases call them close 76% to 97% of the time. With a limit of 5 points it would be 27% to 47%. Related cases lower both. It is stated wherever "close" is used, beside the tokens and the list price of both. It does not replace the comparison above: unless E is better, the README still says that the test found no evidence that the agent is needed to be accurate on documents of this size.

This was made on 2026-12-30, after the test. It changes labels and explanations in the report. Every score, comparison, interval, price and prepared sentence about a result is the same. Commit `1454759` holds the report as it first came out.

4. **Two explanations in the report were wrong.**
   - The last step of the agent that weighs was called "Changed by repairing quotes". An answer is also sent back when it cannot be used at all, because it breaks the required format. On the 143 cases, that explains 7 of the 8 cases gained by this step, and a quote explains 1. It also explains 6 of the 13 cases lost after weighing. The step is now called "Changed by sending an answer back", and the report gives these counts.
   - The report said that the price "as run" is lower where text is reused. In the test it is higher for every version. The command line tool stores most of each prompt in a cache, which costs twice the normal price, and only 19% of the tokens were reused. The report now explains this and says which way it came out.

The same change added the interval of each version's share, and the figures behind these explanations, to the JSON files.

A review of the repository after the test found more. No score was changed because of it.

5. **The price of the whole agreement needed an explanation.** The report now says how much of it comes from the higher price of prompts over 100,000 tokens.
6. **One reply was refused by mistake, probably.** In `contract_39__q11`, version B, the program took a reply for one to a prompt that was cut short, and the case counts as a miss. The check divided the tokens by a number of attempts that is only a guess. Version B could have 110 correct answers instead of 109. The check is corrected for later runs, and the row stays as it is.
7. **A model that is told that its answer was invalid does not see that answer again.** It sees the error and everything before it. This is the same for every version and is left as it is.
