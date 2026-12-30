# Does an agent answer merger-agreement questions better than one search?

These are the 58 development cases, which were used to tune the versions. They do not decide anything. The test uses other agreements.

**On the 58 development cases, the agent that weighs every answer did better than one search followed by one answer. It gave 54 correct and fully cited answers, and one search gave 43. The difference is +19.0 percentage points, with a 95% interval from +10.0 to +32.1 (p = 0.0074). By the rule fixed before the test, this is more than chance would explain. This is a result for the whole design, not for any single step of it. These cases were also used for tuning, so this is not the result of the test.**

On the 58 development cases, the agent that weighs every answer could not be told apart from the same model given the whole agreement and no search. It gave 54 correct and fully cited answers, and the model with the whole agreement gave 51. The difference is +5.2 percentage points, with a 95% interval from 0.0 to +11.9 (p = 0.25). By the rule fixed before the test, that is not distinguishable from chance. It does not show that the two are equally good, because a test of this size can miss a real difference. This run found no evidence that the agent is needed to be accurate on documents of this size. These cases were also used for tuning, so this is not the result of the test. By the rule for closeness, also fixed before the test, the agent is close: the interval leaves out that it is behind by 10 points or more. Per case the agent read 38,521 tokens and the model with the whole agreement 120,104. At list price with nothing cached, that is $0.0064 against $0.0627, output included.

A case is one question about one merger agreement. The 58 cases cover 12 questions and 5 agreements. An answer is correct and fully cited if it matches the lawyers' answer, every quote is in the agreement word for word, and at least one quote is from the passage that the lawyers marked. An unfinished case counts as a miss. [The full rule](../../docs/scoring.md) was fixed before the test.

## What was compared

| Version | What it does |
|---|---|
| One search | Gets short notes on the question. One search with text that a model wrote, then one answer |
| One search, prepared text | One search by meaning, with text prepared from the allowed answers, then one answer |
| Agent | Writes its own searches by meaning, up to eight steps, then one answer |
| Agent, better search | The same, with keyword search added |
| Agent, better search and a written procedure | The same, with a review procedure to follow |
| Agent that always finishes | Agent, better search, with short notes, an answer at its step limit and corrected quotes |
| Agent that weighs every answer | The same, and it lists the wording for and against every allowed answer before it decides |
| Whole agreement, no search | Reads the full text, the question and the short notes in one request, then one answer |

All of them use the same model, claude-haiku-5-5, with the same settings. The short notes say where the answer usually stands and what it is easily confused with. They do not name the allowed answers, and the four versions that get them get the same ones.

## Results on the 58 development cases

| Version | Correct and fully cited | Right answer, citation ignored | Wrong answer | Chose to abstain | Forced to abstain | Finished | Tokens in per case | Tokens out per case | List price per case |
|---|---|---|---|---|---|---|---|---|---|
| One search | 43 | 46 | 6 | 6 | 0 | 58 | 4,944 | 1,078 | $0.0010 |
| One search, prepared text | 34 | 39 | 8 | 11 | 0 | 58 | 4,590 | 999 | $0.0010 |
| Agent | 48 | 50 | 7 | 0 | 0 | 57 | 27,299 | 1,910 | $0.0037 |
| Agent, better search | 49 | 51 | 7 | 0 | 0 | 58 | 24,892 | 1,922 | $0.0035 |
| Agent, better search and a written procedure | 51 | 52 | 4 | 1 | 0 | 57 | 27,517 | 1,967 | $0.0037 |
| Agent that always finishes | 50 | 52 | 6 | 0 | 0 | 58 | 24,555 | 1,873 | $0.0034 |
| Agent that weighs every answer | 54 | 55 | 3 | 0 | 0 | 58 | 38,521 | 5,182 | $0.0064 |
| Whole agreement, no search | 51 | 54 | 4 | 0 | 0 | 58 | 120,104 | 1,062 | $0.0627 |
| Always the most common answer |  | 34 |  |  |  |  |  |  |  |

Finished cases are the right answers, the wrong answers and both kinds of abstention. A forced abstention is not the model's choice: its answer could not be used. "Always the most common answer" gives every question the answer that is most common in the dataset. It reads and quotes nothing, so compare it only with the second column. Tokens and list price are averages over every case that was run, with nothing cached.

## The comparisons

| Agent that weighs every answer, against | Only the agent correct | Only the other correct | Difference in points | 95% interval | p |
|---|---|---|---|---|---|
| One search | 13 | 2 | +19.0 | +10.0 to +32.1 | 0.0074 |
| Whole agreement, no search | 3 | 0 | +5.2 | 0.0 to +11.9 | 0.25 |
| Agent that always finishes | 4 | 0 | +6.9 | +1.7 to +12.3 | 0.12 |

The first row decides the result, and the second was fixed together with it. A difference counts only if p is below 0.05 and the interval leaves out zero. p says how often chance alone would split the cases in the two middle columns at least this unevenly. A difference above zero means that the agent is ahead. The interval comes from drawing the agreements again at random, 10,000 times. p is not adjusted for there being three rows.

The other pairs are only described. No conclusion is drawn from them, and the JSON file beside this page has all of them.

| Agent that weighs every answer, against | Difference in points | 95% interval |
|---|---|---|
| One search, prepared text | +34.5 | +27.1 to +42.4 |
| Agent | +10.3 | +8.3 to +14.3 |
| Agent, better search | +8.6 | +3.4 to +14.0 |
| Agent, better search and a written procedure | +5.2 | −3.4 to +16.1 |

## Calls and cost

| Version | Calls per case | Lawyers' passage shown to the model | List price per case, nothing cached | List price per case, as run |
|---|---|---|---|---|
| One search | 1.0 | 51 of 58 | $0.0010 | $0.0014 |
| One search, prepared text | 1.0 | 47 of 58 | $0.0010 | $0.0005 |
| Agent | 4.1 | 57 of 58 | $0.0037 | $0.0045 |
| Agent, better search | 3.9 | 57 of 58 | $0.0035 | $0.0040 |
| Agent, better search and a written procedure | 4.1 | 57 of 58 | $0.0037 | $0.0042 |
| Agent that always finishes | 4.0 | 58 of 58 | $0.0034 | $0.0047 |
| Agent that weighs every answer | 5.9 | 58 of 58 | $0.0064 | $0.0082 |
| Whole agreement, no search | 1.0 | 58 of 58 | $0.0627 | $0.0097 |

Nobody was billed these prices. The runs used a Claude subscription, and both columns say what the same tokens cost at Anthropic's list prices. "Nothing cached" is the fair comparison. "As run" counts the cache of the command line tool. A token that is stored there costs 2 times the normal price, and one that is reused from there 0.1 times. So "as run" is higher where more was stored than reused, and lower where more was reused. Here 36% of all tokens read were stored and 64% were reused, and "as run" is higher for One search; Agent; Agent, better search; Agent, better search and a written procedure; Agent that always finishes; Agent that weighs every answer, and is lower for One search, prepared text; Whole agreement, no search. How much is reused depends on the order of the cases. Both leave out calls that failed, and the failed attempts of cases that were run again.

## What each step of the agent that weighs did

| Step | Correct after it | Gained | Lost |
|---|---|---|---|
| Draft | 50 |  |  |
| Changed after weighing | 54 | 4 | 0 |
| Changed by sending an answer back | 54 | 0 | 0 |

After weighing, the agent chose a different answer in 4 cases: 4 became right, 0 became wrong and 0 stayed wrong. A case can also be gained or lost with the same answer, because its quotes changed. A second look alone can change an answer, so this table does not show that weighing helps. Only the comparison with the agent without that step can.

An answer is sent back if a quote in it is not in the agreement, or if it cannot be used at all, because it breaks the required format.

On the 58 development cases, the agent with the weighing step could not be told apart from the agent without it. It gave 54 correct and fully cited answers, and the agent without the weighing step gave 50. The difference is +6.9 percentage points, with a 95% interval from +1.7 to +12.3 (p = 0.12). One of the two checks alone would call this a difference, but the rule needs both. By the rule fixed before the test, that is not distinguishable from chance. It does not show that the two are equally good, because a test of this size can miss a real difference. This run found no evidence that weighing helps. These cases were also used for tuning, so this is not the result of the test.

The cases:

- Changed after weighing, gained: contract_3__q09, contract_46__q04, contract_46__q09, contract_5__q06

Where the agent and one search differ, this is the step that last decided the agent's result:

|  | Draft | Changed after weighing | Changed by sending an answer back |
|---|---|---|---|
| Only the agent is correct | 10 | 3 | 0 |
| Only one search is correct | 2 | 0 | 0 |

## Question by question

One search uses one search text per question, so a poor text costs it every case of that question.

| Question | Cases | One search | Agent that weighs every answer | Whole agreement, no search |
|---|---|---|---|---|
| What form of consideration do target stockholders receive in the merger? | 5 | 5 | 5 | 5 |
| What standard governs the target's liability for a no-shop breach committed by its non-officer/director representatives? | 5 | 1 | 4 | 4 |
| How long does the acquirer have to match a competing offer before the target board may change its recommendation? | 5 | 5 | 5 | 5 |
| What efforts standard governs the target's ordinary-course-of-business covenant? | 5 | 3 | 5 | 5 |
| Does the agreement's definition of Knowledge include constructive knowledge? | 5 | 4 | 4 | 4 |
| What forward-looking standard does the Material Adverse Effect definition use (e.g. 'would' vs 'could' reasonably be expected to)? | 5 | 3 | 5 | 4 |
| What percentage-of-assets threshold does the Superior Proposal definition require for an asset-deal alternative? | 5 | 5 | 5 | 5 |
| Does the Intervening Event definition require the event to be unknown, or its consequences unknown, as of signing? | 5 | 3 | 4 | 4 |
| During the tail period, must an acquisition proposal have been publicly disclosed or made known to trigger the termination fee? | 5 | 4 | 4 | 3 |
| What standard must the target board find its fiduciary duties require before taking action on an unsolicited proposal under the no-shop's fiduciary exception? | 3 | 3 | 3 | 3 |
| Does the Material Adverse Effect definition carve out stockholder litigation arising from the merger agreement? | 5 | 4 | 5 | 5 |
| Does the negative interim operating covenant carve out actions required by COVID-19/pandemic measures? | 5 | 3 | 5 | 4 |

## How the run went

In how many cases the program around the model stepped in:

- asked again for a step whose reply could not be used: Agent, 3; Agent, better search, 3; Agent, better search and a written procedure, 2; Agent that always finishes, 5; Agent that weighs every answer, 2
- gave up on that step and asked for the answer: Agent, better search, 1; Agent, better search and a written procedure, 1; Agent that always finishes, 1; Agent that weighs every answer, 1
- sent an invalid answer back once: One search, 2; Agent, 1; Agent, better search, 1; Agent, better search and a written procedure, 1; Agent that always finishes, 1
- asked for an answer when a ninth tool call was requested: Agent that always finishes, 1; Agent that weighs every answer, 1
- sent back a weighing that was invalid or left out an answer: Agent that weighs every answer, 1

Repeats, pauses and settings:

- Cases run again after the model service failed them: none.
- Failed calls repeated within a case: none.
- Pauses: none recorded.
- Settings: claude-haiku-5-5, effort medium, claude command line tool 2.1.358, version 2 of the program around the model.

### Tuning

2 rounds of changes, on development cases only:

- Round 1: Every version is asked to quote the whole clause that decides the answer, not only its key words. Reason: A1, E and W gave right answers whose quotes were too short or left out the deciding words.
- Round 2: A1, E1, E and W get the same short notes on each question, and A1's search texts are written again with the notes in view. Reason: Version D had such notes and scored higher than E in the first run with fewer calls. The remaining mistakes were about reading a clause, not about finding it.

Correct and fully cited answers on the development cases:

| Version | Before tuning | After round 1 | After round 2 |
|---|---|---|---|
| One search | 38 | 39 | 43 |
| One search, prepared text | 33 | 36 | 34 |
| Agent | 43 | 47 | 48 |
| Agent, better search | 45 | 50 | 49 |
| Agent, better search and a written procedure | 51 | 49 | 51 |
| Agent that always finishes | 45 | 50 | 50 |
| Agent that weighs every answer | 47 | 51 | 54 |
| Whole agreement, no search | 51 | 49 | 51 |

## Limits

- **Few questions and agreements.** 12 questions and 5 agreements. The result says little about others.
- **One run per case.** The same model can answer differently the next time, so part of every difference is noise.
- **One model.** Only claude-haiku-5-5 was tested.
- **The model may know the answers.** The dataset has been public since January 2023, so it may have been in the training data. All versions share this, but it can raise every score.
- **The written procedure gives a hint.** For five of the questions (form of payment, no-shop liability, ordinary course, Material Adverse Effect wording, fiduciary duties), the notes that "Agent, better search and a written procedure" reads list the most common answer first. The short notes that other versions get were made from these, without the lines that name the answers.
- **Where the notes come from.** They were committed together with the first results on 24 of the test cases, so nothing proves that they were written without knowing those. The 143 other cases had not been run.
- **Extra text in every prompt.** The command line tool adds a few lines of its own, such as the date, the operating system and the email address of the account. They do not depend on the version.
- **Wording of the questions.** Their plain wording is not the lawyers'. It was written for this project.
