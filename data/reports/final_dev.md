# Does an agent answer merger-agreement questions better than one search?

These are the 58 development cases, which were used to tune the versions. They do not decide anything. The test uses other agreements.

**On the 58 development cases, the agent that weighs every answer did better than one search followed by one answer. It gave 51 correct and fully cited answers, and one search gave 39. The difference is +20.7 percentage points, with a 95% interval from +13.8 to +25.9 (p = 0.0005). By the rule fixed before the test, this is more than chance would explain. This is a result for the whole design, not for any single step of it. These cases were also used for tuning, so this is not the result of the test.**

On the 58 development cases, the agent that weighs every answer could not be told apart from the same model given the whole agreement and no search. It gave 51 correct and fully cited answers, and the model with the whole agreement gave 49. The difference is +3.4 percentage points, with a 95% interval from −7.0 to +15.0 (p = 0.69). By the rule fixed before the test, that is not distinguishable from chance. It does not show that the two are equally good, because a test of this size can miss a real difference. This run found no evidence that the agent is needed for documents of this size. These cases were also used for tuning, so this is not the result of the test.

A case is one question about one merger agreement. The 58 cases cover 12 questions and 5 agreements. An answer is correct and fully cited if it matches the lawyers' answer, every quote is in the agreement word for word, and at least one quote is from the passage that the lawyers marked. An unfinished case counts as a miss. [The full rule](../../docs/scoring.md) was fixed before the test.

## What was compared

| Version | What it does |
|---|---|
| One search | One search with text that a model wrote, then one answer |
| One search, prepared text | One search by meaning, with text prepared from the allowed answers, then one answer |
| Agent | Writes its own searches by meaning, up to eight steps, then one answer |
| Agent, better search | The same, with keyword search added |
| Agent, better search and a written procedure | The same, with a review procedure to follow |
| Agent that always finishes | Agent, better search, which also answers at its step limit and corrects its quotes |
| Agent that weighs every answer | The same, and it lists the wording for and against every allowed answer before it decides |
| Whole agreement, no search | Reads the full text and the question in one request, then one answer |

All of them use the same model, claude-haiku-5-5, with the same settings.

## Results on the 58 development cases

| Version | Correct and fully cited | Right answer, citation ignored | Wrong answer | Chose to abstain | Forced to abstain | Finished |
|---|---|---|---|---|---|---|
| One search | 39 | 43 | 9 | 6 | 0 | 58 |
| One search, prepared text | 36 | 39 | 9 | 10 | 0 | 58 |
| Agent | 47 | 50 | 6 | 0 | 0 | 56 |
| Agent, better search | 50 | 51 | 6 | 0 | 0 | 57 |
| Agent, better search and a written procedure | 49 | 51 | 7 | 0 | 0 | 58 |
| Agent that always finishes | 50 | 51 | 7 | 0 | 0 | 58 |
| Agent that weighs every answer | 51 | 52 | 6 | 0 | 0 | 58 |
| Whole agreement, no search | 49 | 51 | 6 | 0 | 0 | 57 |
| Always the most common answer |  | 34 |  |  |  |  |

Finished cases are the right answers, the wrong answers and both kinds of abstention. A forced abstention is not the model's choice: its answer could not be used. "Always the most common answer" gives every question the answer that is most common in the dataset. It reads and quotes nothing, so compare it only with the second column.

## The comparisons

| Agent that weighs every answer, against | Only the agent correct | Only the other correct | Difference in points | 95% interval | p |
|---|---|---|---|---|---|
| One search | 12 | 0 | +20.7 | +13.8 to +25.9 | 0.0005 |
| Whole agreement, no search | 4 | 2 | +3.4 | −7.0 to +15.0 | 0.69 |
| Agent that always finishes | 1 | 0 | +1.7 | 0.0 to +5.1 | 1.00 |

The first row decides the result, and the second was fixed together with it. A difference counts only if p is below 0.05 and the interval leaves out zero. p says how often chance alone would split the cases in the two middle columns at least this unevenly. A difference above zero means that the agent is ahead. The interval comes from drawing the agreements again at random, 10,000 times. p is not adjusted for there being three rows.

The other pairs are only described. No conclusion is drawn from them, and the JSON file beside this page has all of them.

| Agent that weighs every answer, against | Difference in points | 95% interval |
|---|---|---|
| One search, prepared text | +25.9 | +10.3 to +40.7 |
| Agent | +6.9 | +3.4 to +8.9 |
| Agent, better search | +1.7 | 0.0 to +5.1 |
| Agent, better search and a written procedure | +3.4 | −3.5 to +10.3 |

## Calls and cost

| Version | Calls per case | Lawyers' passage shown to the model | List price per case, nothing cached | List price per case, as run |
|---|---|---|---|---|
| One search | 1.0 | 49 of 58 | $0.0010 | $0.0013 |
| One search, prepared text | 1.0 | 47 of 58 | $0.0010 | $0.0013 |
| Agent | 4.1 | 57 of 58 | $0.0037 | $0.0055 |
| Agent, better search | 3.8 | 58 of 58 | $0.0036 | $0.0051 |
| Agent, better search and a written procedure | 4.3 | 57 of 58 | $0.0039 | $0.0052 |
| Agent that always finishes | 3.8 | 58 of 58 | $0.0034 | $0.0043 |
| Agent that weighs every answer | 5.8 | 58 of 58 | $0.0065 | $0.0079 |
| Whole agreement, no search | 1.0 | 58 of 58 | $0.0641 | $0.0100 |

Nobody was billed these prices. The runs used a Claude subscription, and both columns say what the same tokens cost at Anthropic's list prices. "Nothing cached" is the fair comparison. "As run" is lower where a call could reuse text that an earlier call had sent, which depends on the order of the cases. Both leave out calls that failed, and the failed attempts of cases that were run again.

## What each step of the agent that weighs did

| Step | Correct after it | Gained | Lost |
|---|---|---|---|
| Draft | 49 |  |  |
| Changed after weighing | 50 | 2 | 1 |
| Changed by repairing quotes | 51 | 1 | 0 |

After weighing, the agent chose a different answer in 1 case: 1 became right, 0 became wrong and 0 stayed wrong. A case can also be gained or lost with the same answer, because its quotes changed. A second look alone can change an answer, so this table does not show that weighing helps. Only the comparison with the agent without that step can.

On the 58 development cases, the agent with the weighing step could not be told apart from the agent without it. It gave 51 correct and fully cited answers, and the agent without the weighing step gave 50. The difference is +1.7 percentage points, with a 95% interval from 0.0 to +5.1 (p = 1.00). By the rule fixed before the test, that is not distinguishable from chance. It does not show that the two are equally good, because a test of this size can miss a real difference. This run found no evidence that weighing helps. These cases were also used for tuning, so this is not the result of the test.

The cases:

- Changed after weighing, gained: contract_46__q07, contract_46__q12
- Changed after weighing, lost: contract_1__q07
- Changed by repairing quotes, gained: contract_1__q07

Where the agent and one search differ, this is the step that last decided the agent's result:

|  | Draft | Changed after weighing | Changed by repairing quotes |
|---|---|---|---|
| Only the agent is correct | 12 | 0 | 0 |
| Only one search is correct | 0 | 0 | 0 |

## Question by question

One search uses one search text per question, so a poor text costs it every case of that question.

| Question | Cases | One search | Agent that weighs every answer | Whole agreement, no search |
|---|---|---|---|---|
| What form of consideration do target stockholders receive in the merger? | 5 | 4 | 5 | 5 |
| What standard governs the target's liability for a no-shop breach committed by its non-officer/director representatives? | 5 | 0 | 4 | 4 |
| How long does the acquirer have to match a competing offer before the target board may change its recommendation? | 5 | 4 | 5 | 5 |
| What efforts standard governs the target's ordinary-course-of-business covenant? | 5 | 3 | 4 | 4 |
| Does the agreement's definition of Knowledge include constructive knowledge? | 5 | 4 | 4 | 4 |
| What forward-looking standard does the Material Adverse Effect definition use (e.g. 'would' vs 'could' reasonably be expected to)? | 5 | 4 | 4 | 4 |
| What percentage-of-assets threshold does the Superior Proposal definition require for an asset-deal alternative? | 5 | 5 | 5 | 4 |
| Does the Intervening Event definition require the event to be unknown, or its consequences unknown, as of signing? | 5 | 4 | 4 | 4 |
| During the tail period, must an acquisition proposal have been publicly disclosed or made known to trigger the termination fee? | 5 | 2 | 3 | 4 |
| What standard must the target board find its fiduciary duties require before taking action on an unsolicited proposal under the no-shop's fiduciary exception? | 3 | 3 | 3 | 2 |
| Does the Material Adverse Effect definition carve out stockholder litigation arising from the merger agreement? | 5 | 3 | 5 | 5 |
| Does the negative interim operating covenant carve out actions required by COVID-19/pandemic measures? | 5 | 3 | 5 | 4 |

## How the run went

In how many cases the program around the model stepped in:

- asked again for a step whose reply could not be used: Agent, 3; Agent, better search, 1; Agent, better search and a written procedure, 4; Agent that weighs every answer, 1
- gave up on that step and asked for the answer: Agent, 1
- sent an invalid answer back once: One search, 2; One search, prepared text, 1; Agent, 1; Agent that always finishes, 1; Agent that weighs every answer, 1; Whole agreement, no search, 1
- asked for an answer when a ninth tool call was requested: Agent that always finishes, 1
- sent back an answer with a quote that is not in the agreement: Agent that always finishes, 2
- sent back a weighing that was invalid or left out an answer: Agent that weighs every answer, 1

Repeats, pauses and settings:

- Cases run again after the model service failed them: none.
- Failed calls repeated within a case: none.
- Pauses: none recorded.
- Settings: claude-haiku-5-5, effort medium, claude command line tool 2.1.358, version 2 of the program around the model.

### Tuning

1 round of changes, on development cases only:

- Round 1: Every version is asked to quote the whole clause that decides the answer, not only its key words. Reason: A1, E and W gave right answers whose quotes were too short or left out the deciding words.

Correct and fully cited answers on the development cases:

| Version | Before tuning | After round 1 |
|---|---|---|
| One search | 38 | 39 |
| One search, prepared text | 33 | 36 |
| Agent | 43 | 47 |
| Agent, better search | 45 | 50 |
| Agent, better search and a written procedure | 51 | 49 |
| Agent that always finishes | 45 | 50 |
| Agent that weighs every answer | 47 | 51 |
| Whole agreement, no search | 51 | 49 |

## Limits

- **Few questions and agreements.** 12 questions and 5 agreements. The result says little about others.
- **One run per case.** The same model can answer differently the next time, so part of every difference is noise.
- **One model.** Only claude-haiku-5-5 was tested.
- **The model may know the answers.** The dataset has been public since January 2023, so it may have been in the training data. All versions share this, but it can raise every score.
- **The written procedure gives a hint.** For five of the questions (form of payment, no-shop liability, ordinary course, Material Adverse Effect wording, fiduciary duties), the notes that "Agent, better search and a written procedure" reads list the most common answer first. The other versions do not see these notes.
- **Extra text in every prompt.** The command line tool adds a few lines of its own, such as the date and the operating system. They do not depend on the version.
- **Questions by the author.** The plain wording of the questions was written for this project.
