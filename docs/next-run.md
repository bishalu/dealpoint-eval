# Plan for the next comparison

> **Superseded on 2026-12-29, before any run:** the sections on the model, the cost, the power and the deciding comparison. New runs use Claude Haiku 5.5, and the deciding comparison will be the new version against a version A that searches with model-written text, on the 143 unused test questions.

Written on 2026-12-29, before any of these runs. Nothing below has been run. If the plan changes, the change and its reason are added here, and the original text stays.

## The question

Does version E answer more questions correctly than version C? E uses C's search, tools, prompt and model. Only its loop differs, in three ways:

- a ninth tool call leads to an answer from what was already read, where C stops with nothing
- a quote that is not in the agreement goes back to the model, at most twice
- an answer that still cannot be used becomes an abstention marked as forced

Versions A, B and D run beside them on the same cases, so that all five stand in one table.

All five use harness 2, the settings around the model ([`harness.py`](../dealpoint/agent/harness.py)). It fixes four faults that every earlier run had:

- **A step cut off by the token limit passed for "finished searching".** It is now asked for again, with up to four times the room.
- **Hidden reasoning could use up the answer.** All 13 failures in the repeat comparison ended at the token limit. glm-5.3-flash cannot turn reasoning off and uses the most by default, so it is now asked for the least it accepts.
- **Text was cut at 1,500 characters while the record said that all of it was shown.** Search results are now shown whole, long sections and definitions have pages, and the record holds what was shown.
- **The allowed answers were listed with the dataset's most common one first.** They are now in an order drawn for each case, the same for every version, and each row records it.

Every earlier run counts as harness 1. The code refuses to compare the two, so the published results cannot be set beside the new ones.

## Steps

1. **Write search queries** (`just write-queries --yes`). A model writes queries from the 12 plain questions. Then `just plain-search` measures them on the development questions, free of charge. The plain question alone already finds the passage in the first five results for 42 of 58 cases with combined search, and 45 with reranking ([plain_search.md](../data/reports/plain_search.md)), so that is what the written queries have to beat. This measures search alone: no version uses these queries, because E would then differ from C in two ways.
2. **Development baseline** (`just five-versions dev`). All five versions on the 58 development cases.
3. **Tuning**, on the development cases only. See the next section.
4. **Report code.** The report on five versions does not exist yet. It is written and tested on the development rows before the freeze, so that nobody chooses how to count after seeing test results.
5. **Freeze** (`just five-versions freeze`), then commit the file. It records the commit and hashes of the code, prompts, case files and dependencies, with the model, index, harness and all five versions. The test stage refuses to start if any of them has changed, except the commit.
6. **Test run** (`just five-versions test`), once: 167 test cases and 30 redacted cases for all five versions.

## What may be tuned

Only on development cases, and only before the freeze:

- the reasoning setting (low or high) and the two token limits
- how many characters one page shows
- how often a quote may be sent back, and the wording of that message

The first two apply to all versions alike. A change to them gets a new harness number, and all five versions are run again on the development cases. The eight-call limit, the scoring rule, the questions, the system prompt and the search settings stay as they are.

## How it is judged

The rule is in [scoring.md](scoring.md). Three results are reported separately, whatever they show:

| Cases | Why separately |
|---|---|
| All 167 test cases | the main result |
| The 143 never used before | the only untouched ones |
| The 24 used earlier | chosen to be hard, and used to find faults in the runner |

**E is an improvement on C** if, on the 167, p is below 0.05 in the exact McNemar test **and** the 95% interval lies above zero. The result on the 143 must point the same way; if it does not, the claim is dropped. This is the only comparison that decides anything. The other nine pairs are shown as description, with a note that p is not adjusted for their number.

Shown beside it:

- **The 30 redacted cases.** E must not choose to abstain less often than C there. A forced abstention does not count as correct.
- **Which steps fired.** Each row records them. Cases that E gains are split into those where the limit or a repair was involved and those where neither was. Gains of the second kind are chance or harness 2, not the new loop, and nothing is credited to LangGraph itself.
- **The simple baseline.** Always giving the most common answer gets 77 of the 167 right without any citation. It is compared with "right answer, citation ignored" only.

## How likely the run is to show a difference

The test looks only at the cases where exactly one version is correct. In the saved runs, two versions differed on 25% to 33% of the 24 cases. This is the chance of p below 0.05 with 167 cases (`python -m dealpoint.eval.power`):

| True gain | versions differ on 20% | versions differ on 25% | versions differ on 33% |
|---|---|---|---|
| 5 points | 24% | 21% | 17% |
| 8 points | 58% | 49% | 39% |
| 10 points | 80% | 70% | 57% |
| 12 points | 93% | 86% | 74% |
| 15 points | 100% | 98% | 92% |
| 20 points | 100% | 100% | 100% |

So the run will probably show a true gain of 12 points or more and probably miss one of 5. These figures are on the generous side: questions about one agreement are related, and the interval must agree as well. If that makes 167 cases worth about 111, the chance of showing a 10-point gain falls from 70% to 49% at 25% disagreement. The 24 cases that the disagreement rates come from were hard ones on harness 1, so the development baseline replaces them before the freeze.

A gain of that size is possible but not assured. C reached the tool limit in 10 of its 32 saved cases on glm-5.3-flash. If a third of those became correct, that would be about 10 points. Harness 2 may also lower that share, which would leave E less to gain.

If the result is "not distinguishable from chance", that is what gets reported. It will not mean that the versions are equal, and the test cases will not be run a second time to look for a better result.

## Cost

One model, `z-ai/glm-5.3-flash`. The expected cost per case is the average in the ledger for each version. E has never run, so it is priced at twice C.

| Step | Cases | Expected | Worst case |
|---|---|---|---|
| Write search queries | 12 calls | $0.01 | $0.01 |
| Development baseline | 5 × 58 | $0.74 | $3.43 |
| One more development run after tuning | 5 × 58 | $0.74 | $3.43 |
| Test run | 5 × 197 | $2.52 | $11.66 |
| **Total** | | **$4.01** | **$18.53** |

The worst case prices every case at twice the dearest one recorded for its version. That covers retries and the longer text that harness 2 shows. It is not a mathematical limit: the spending cap is. The cap is checked before each version and after every case, and a stopped run resumes without paying again for finished cases. It counts everything in the ledger, now $3.71, so allowing the worst case means `MAX_OPENROUTER_SPEND_USD=22.25`. The average for harness 2 replaces these figures as soon as the first development cases have run.

## When a call to the model fails

A failed case used to be final. An outage would then count as wrong answers for whichever version was running. In this run:

- **Only failures of the service are run again:** timeouts, dropped connections, rate limits, server errors, and an account that is out of credit or refused. A tool limit, an invalid answer or a request that the service rejects as malformed is a result, and stays.
- Each call is already tried several times. A case that still fails is run again from the start when the same command is repeated, **at most twice**, by the same rule for every version.
- The row keeps the reason and the cost of each failed attempt. The report says how many cases per version were run again.
- A case that fails all three times counts as a miss.
- The report is made only when no case is left to run again.

## Known limits

- One model. Whether E helps another one is not tested.
- One run per case. The service does not promise the same answer twice, so part of any difference is noise.
- The 58 development cases come from 5 agreements and the test cases from 15. Results say little about agreements unlike these.
- Version A searches with text prepared in advance for each question, by someone who knew the questions and their possible answers. The other versions write their own.
- The plain questions were written for this project, by the same hand as that search text.
