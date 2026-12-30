# How answers are scored

This rule was written before any run on the full test set. It is applied unchanged to the runs that already existed, by recomputing them from their saved rows. Those earlier results were known when it was written, and the last section says what changed.

The code is `dealpoint/eval/scoring_rule.py` for the rule and `dealpoint/eval/paired_comparison.py` for the statistics.

## Headline: correct and fully cited

An answerable case is one where the dataset has an answer and the passage it came from. Law students labelled both and an experienced lawyer checked them, so this page calls them the lawyers' answer and the lawyers' passage. It is **correct** when all three hold:

1. The answer is the lawyers' answer.
2. Every quote is found in the agreement word for word, after both texts are normalised for spacing, quote marks and dashes.
3. At least one quote overlaps the lawyers' passage by 50 characters or more. A quote shorter than that can never pass; every test case has a long enough passage.

The score is the number of correct cases divided by **all answerable cases the version was assigned**. A case that hit the tool limit, failed, or has no saved row is a miss. So is an abstention, because these cases have an answer. A finished case is never run again. On harness 1 that was also true of failed cases. From harness 2 on there are two exceptions, the same for every version. A case that the model service failed, by an outage for example, is run again at most twice, and its row says so. A case that was cut off because the account's usage limit was reached gets no row, and is run when the run continues. The report lists both.

Reported beside it, over the same cases:

- **finished**: the share that ended in an answer or an abstention, not in a tool limit, a failure or a gap
- **wrong answer**: the share answered with something other than the lawyers' answer
- **chose to abstain** and **forced to abstain**, as defined below
- **cost per case**: divided by all the cases run, no-answer cases included. For runs through OpenRouter it is the recorded spending. Spending on abandoned runs is in the ledger and not in this figure
- **list price per case**, for runs through a Claude subscription: what the same tokens would cost at Anthropic's list prices. Nobody paid it, and it is never added to recorded spending. It is given twice. "Nothing cached" prices every prompt token in full, and is used to compare versions. "As run" also depends on the order of the cases, because a call can reuse text that an earlier call sent. Failed attempts are listed separately

## Cases with no answer

Forty cases test whether a version can decline to answer. They are never mixed into the headline.

In the **thirty redacted cases** the lawyers' clause was deleted from the agreement. Only an abstention that the model chose is correct. These endings are not:

- stopping at the tool limit, or failing: the model never decided anything
- a **forced abstention**: the harness replaced an invalid answer, or an answer whose quote it could not find, with an abstention. This is useful behaviour, but it is the harness's and not the model's judgement, so it has its own column. Runs saved before this was recorded had no forced abstentions.

The **ten out-of-scope cases** ask something no merger agreement answers. ABSTAIN was the only answer their format allowed, so any run that finishes is right. They test nothing. They are left out of the results, and later comparisons do not run them.

## Comparing two versions

Versions are compared case by case, on the answerable cases both were assigned. Both must have run on the same **harness**, the token limits and other settings around the model that all versions share (`dealpoint/agent/harness.py`). The comparisons saved up to September 2026 are from harness 1, and the final comparison is made on harness 2. The code refuses to compare runs from different ones. The final report also refuses rows that differ in model, effort setting or version of the command line tool.

- An exact two-sided **McNemar test** looks at the cases where only one of the two is correct, and asks how often a fair coin would split them at least that unevenly.
- A **95% bootstrap interval** for the difference resamples whole agreements 10,000 times with a fixed seed, because questions about one agreement are not independent.

Which comparison decides a result is fixed before the run. For the final comparison, [next-run.md](next-run.md) names it, and the other pairs in its report are only described.

A difference is called more than chance only when p is below 0.05 **and** the interval leaves out zero. Otherwise the report says that it is not distinguishable from chance. That does not mean the versions are equal: with few cases, only a large difference could show.

Limits of these methods:

- The McNemar test treats cases as independent, which they are not quite. That is why the interval is also required.
- With as few as 8 to 15 agreements, a bootstrap interval tends to be too narrow.
- p is not adjusted for the number of pairs in a table. One p just under 0.05 among many pairs is weak evidence.

## Secondary figures

- **Right answer, citation ignored** is shown beside the score of always giving the most common answer to each question. That baseline reads nothing and cites nothing, so it is compared with this figure and never with the headline. It gets 77 of the 167 test cases right. It gets none of the 24 cases used in the first comparisons, because those were picked to be ones it gets wrong, and so all 77 are among the other 143. In the redacted cases it is never right.
- **`grounded_accuracy`** was the headline before. It is still in the reports, over the cases it can score.
- Search, tool use, latency, procedure-following and the model judges' scores describe how a version works. They do not decide which is better.

## What changed, and why

The old headline had two faults:

- It averaged only the cases that produced an answer. A version could raise its score by failing on hard cases, and versions were compared on different cases. Version A's 76.5% was 13 of the 17 cases it answered; it is 13 of the 24 it was given.
- It gave credit when one quote was real and another was nowhere in the agreement. Requiring every quote to be found takes one case from version B and two from version C.

A tool-limit stop on an answerable case also counted as a correct decision not to abstain. It no longer does. The saved rows still hold the old value, and the reports work it out again.
