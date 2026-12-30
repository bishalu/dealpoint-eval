# Does an agent answer merger-agreement questions better than one search?

**On the 143 test cases that had never been run before, the agent that weighs every answer did better than one search followed by one answer. It gave 123 correct and fully cited answers, and one search gave 105. The difference is +12.6 percentage points, with a 95% interval from +4.6 to +21.2 (p = 0.0021). By the rule fixed before the test, this is more than chance would explain. This is a result for the whole design, not for any single step of it.**

On the 143 test cases that had never been run before, the agent that weighs every answer could not be told apart from the same model given the whole agreement and no search. It gave 123 correct and fully cited answers, and the model with the whole agreement gave 119. The difference is +2.8 percentage points, with a 95% interval from −3.3 to +10.1 (p = 0.52). By the rule fixed before the test, that is not distinguishable from chance. It does not show that the two are equally good, because a test of this size can miss a real difference. This test found no evidence that the agent is needed to be accurate on documents of this size. By the rule for closeness, also fixed before the test, the agent is close: the interval leaves out that it is behind by 10 points or more. Per case the agent read 56,313 tokens and the model with the whole agreement 110,484. At list price with nothing cached, that is $0.0087 against $0.0429, output included.

A case is one question about one merger agreement. The 143 cases cover 12 questions and 15 agreements. The cases are new, but 12 of the 15 agreements were used earlier, with other questions. An answer is correct and fully cited if it matches the lawyers' answer, every quote is in the agreement word for word, and at least one quote is from the passage that the lawyers marked. An unfinished case counts as a miss. [The full rule](../../docs/scoring.md) was fixed before the test.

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

## Results on the 143 new test cases

| Version | Correct and fully cited | Right answer, citation ignored | Wrong answer | Chose to abstain | Forced to abstain | Finished | Tokens in per case | Tokens out per case | List price per case |
|---|---|---|---|---|---|---|---|---|---|
| One search | 105 | 118 | 15 | 10 | 0 | 143 | 4,792 | 1,094 | $0.0010 |
| One search, prepared text | 84 | 99 | 26 | 18 | 0 | 143 | 4,688 | 1,064 | $0.0010 |
| Agent | 109 | 117 | 21 | 1 | 0 | 139 | 35,803 | 2,130 | $0.0046 |
| Agent, better search | 109 | 118 | 22 | 0 | 0 | 140 | 30,830 | 2,047 | $0.0041 |
| Agent, better search and a written procedure | 117 | 129 | 10 | 0 | 0 | 139 | 36,209 | 2,287 | $0.0048 |
| Agent that always finishes | 117 | 123 | 17 | 2 | 1 | 143 | 34,627 | 2,211 | $0.0046 |
| Agent that weighs every answer | 123 | 130 | 13 | 0 | 0 | 143 | 56,313 | 6,069 | $0.0087 |
| Whole agreement, no search | 119 | 126 | 15 | 1 | 0 | 142 | 110,484 | 1,203 | $0.0429 |
| Always the most common answer |  | 77 |  |  |  |  |  |  |  |

Finished cases are the right answers, the wrong answers and both kinds of abstention. A forced abstention is not the model's choice: its answer could not be used. "Always the most common answer" gives every question the answer that is most common in the dataset. It reads and quotes nothing, so compare it only with the second column. Tokens and list price are averages over every case that was run, with nothing cached.

## The comparisons

| Agent that weighs every answer, against | Only the agent correct | Only the other correct | Difference in points | 95% interval | p |
|---|---|---|---|---|---|
| One search | 25 | 7 | +12.6 | +4.6 to +21.2 | 0.0021 |
| Whole agreement, no search | 13 | 9 | +2.8 | −3.3 to +10.1 | 0.52 |
| Agent that always finishes | 13 | 7 | +4.2 | −0.7 to +9.4 | 0.26 |

The first row decides the result, and the second was fixed together with it. A difference counts only if p is below 0.05 and the interval leaves out zero. p says how often chance alone would split the cases in the two middle columns at least this unevenly. A difference above zero means that the agent is ahead. The interval comes from drawing the agreements again at random, 10,000 times. p is not adjusted for there being three rows.

The other pairs are only described. No conclusion is drawn from them, and the JSON file beside this page has all of them.

| Agent that weighs every answer, against | Difference in points | 95% interval |
|---|---|---|
| One search, prepared text | +27.3 | +20.1 to +34.6 |
| Agent | +9.8 | +4.0 to +16.1 |
| Agent, better search | +9.8 | +3.4 to +16.8 |
| Agent, better search and a written procedure | +4.2 | −3.5 to +11.9 |

## Each set of cases by itself

Correct and fully cited, and in brackets the right answers with the citation ignored:

| Version | 143 new | all 167 | 24 used earlier |
|---|---|---|---|
| One search | 105 (118) | 122 (135) | 17 (17) |
| One search, prepared text | 84 (99) | 102 (117) | 18 (18) |
| Agent | 109 (117) | 128 (136) | 19 (19) |
| Agent, better search | 109 (118) | 130 (140) | 21 (22) |
| Agent, better search and a written procedure | 117 (129) | 138 (151) | 21 (22) |
| Agent that always finishes | 117 (123) | 138 (144) | 21 (21) |
| Agent that weighs every answer | 123 (130) | 140 (148) | 17 (18) |
| Whole agreement, no search | 119 (126) | 140 (147) | 21 (21) |
| Always the most common answer | (77) | (77) | (0) |

The 24 cases used earlier were picked because the most common answer to them is wrong, and their mistakes informed the design of the agent. The first and the last column add up to the middle one.

In 30 more cases, the clause with the answer was deleted from the agreement. Only saying that there is no answer is right:

| Version | 24 new | all 30 | 6 used earlier | Forced to abstain, of all 30 | Answered anyway, of all 30 |
|---|---|---|---|---|---|
| One search | 10 | 13 | 3 | 0 | 17 |
| One search, prepared text | 12 | 14 | 2 | 0 | 16 |
| Agent | 0 | 2 | 2 | 0 | 10 |
| Agent, better search | 3 | 4 | 1 | 0 | 14 |
| Agent, better search and a written procedure | 4 | 8 | 4 | 0 | 9 |
| Agent that always finishes | 9 | 12 | 3 | 0 | 18 |
| Agent that weighs every answer | 5 | 7 | 2 | 0 | 23 |
| Whole agreement, no search | 11 | 15 | 4 | 0 | 15 |
| Always the most common answer | 0 | 0 | 0 | 0 | 30 |

## Calls and cost

| Version | Calls per case | Lawyers' passage shown to the model | List price per case, nothing cached | List price per case, as run |
|---|---|---|---|---|
| One search | 1.0 | 129 of 143 | $0.0010 | $0.0014 |
| One search, prepared text | 1.0 | 117 of 143 | $0.0010 | $0.0013 |
| Agent | 4.6 | 136 of 143 | $0.0046 | $0.0069 |
| Agent, better search | 4.4 | 136 of 143 | $0.0041 | $0.0058 |
| Agent, better search and a written procedure | 4.8 | 139 of 143 | $0.0048 | $0.0063 |
| Agent that always finishes | 4.6 | 138 of 143 | $0.0046 | $0.0066 |
| Agent that weighs every answer | 6.8 | 138 of 143 | $0.0087 | $0.0118 |
| Whole agreement, no search | 1.0 | 143 of 143 | $0.0429 | $0.0752 |

Nobody was billed these prices. The runs used a Claude subscription, and both columns say what the same tokens cost at Anthropic's list prices. "Nothing cached" is the fair comparison. "As run" counts the cache of the command line tool. A token that is stored there costs 2 times the normal price, and one that is reused from there 0.1 times. So "as run" is higher where more was stored than reused, and lower where more was reused. Here 81% of all tokens read were stored and 19% were reused, and "as run" is higher for every version. How much is reused depends on the order of the cases. Both leave out calls that failed, and the failed attempts of cases that were run again.

The model costs five times as much per token when a prompt is longer than 100,000 tokens. "Whole agreement, no search" goes over that in 121 cases and costs $0.0635 there, against $0.0083 for "Agent that weighs every answer". In the other 76 it costs $0.0100 against $0.0092, so there the agent saves little. Many questions about one agreement, asked in a row, could also reuse the stored agreement and make "Whole agreement, no search" much cheaper. That was not measured.

## What each step of the agent that weighs did

| Step | Correct after it | Gained | Lost |
|---|---|---|---|
| Draft | 118 |  |  |
| Changed after weighing | 115 | 10 | 13 |
| Changed by sending an answer back | 123 | 8 | 0 |

After weighing, the agent chose a different answer in 10 cases: 7 became right, 3 became wrong and 0 stayed wrong. A case can also be gained or lost with the same answer, because its quotes changed. A second look alone can change an answer, so this table does not show that weighing helps. Only the comparison with the agent without that step can.

An answer is sent back if a quote in it is not in the agreement, or if it cannot be used at all, because it breaks the required format. Of the 8 cases gained by sending an answer back, 7 had an answer that could not be used and 1 a quote that is not in the agreement. Of the 13 cases lost after weighing, 6 had an answer that could not be used, and 5 of these were won back when it was sent back. Of the 10 cases gained after weighing, 1 had a draft that could not be used.

On the 143 test cases that had never been run before, the agent with the weighing step could not be told apart from the agent without it. It gave 123 correct and fully cited answers, and the agent without the weighing step gave 117. The difference is +4.2 percentage points, with a 95% interval from −0.7 to +9.4 (p = 0.26). By the rule fixed before the test, that is not distinguishable from chance. It does not show that the two are equally good, because a test of this size can miss a real difference. This test found no evidence that weighing helps.

The cases:

- Changed after weighing, gained: contract_128__q01, contract_128__q02, contract_144__q12, contract_4__q02, contract_4__q05, contract_67__q08, contract_6__q02, contract_75__q07, contract_7__q03, contract_8__q05
- Changed after weighing, lost: contract_103__q03, contract_103__q07, contract_144__q08, contract_14__q09, contract_31__q03, contract_39__q06, contract_4__q07, contract_4__q09, contract_67__q11, contract_6__q01, contract_77__q04, contract_8__q07, contract_8__q09
- Changed by sending an answer back, gained: contract_103__q03, contract_144__q07, contract_31__q03, contract_39__q06, contract_4__q07, contract_67__q11, contract_8__q07, contract_99__q07

Where the agent and one search differ, this is the step that last decided the agent's result:

|  | Draft | Changed after weighing | Changed by sending an answer back |
|---|---|---|---|
| Only the agent is correct | 18 | 5 | 2 |
| Only one search is correct | 3 | 4 | 0 |

## Question by question

One search uses one search text per question, so a poor text costs it every case of that question.

| Question | Cases | One search | Agent that weighs every answer | Whole agreement, no search |
|---|---|---|---|---|
| What form of consideration do target stockholders receive in the merger? | 13 | 10 | 11 | 12 |
| What standard governs the target's liability for a no-shop breach committed by its non-officer/director representatives? | 11 | 6 | 10 | 9 |
| How long does the acquirer have to match a competing offer before the target board may change its recommendation? | 11 | 9 | 11 | 10 |
| What efforts standard governs the target's ordinary-course-of-business covenant? | 13 | 12 | 11 | 13 |
| Does the agreement's definition of Knowledge include constructive knowledge? | 13 | 6 | 9 | 8 |
| What forward-looking standard does the Material Adverse Effect definition use (e.g. 'would' vs 'could' reasonably be expected to)? | 13 | 11 | 13 | 11 |
| What percentage-of-assets threshold does the Superior Proposal definition require for an asset-deal alternative? | 13 | 12 | 12 | 9 |
| Does the Intervening Event definition require the event to be unknown, or its consequences unknown, as of signing? | 8 | 7 | 7 | 8 |
| During the tail period, must an acquisition proposal have been publicly disclosed or made known to trigger the termination fee? | 13 | 7 | 7 | 7 |
| What standard must the target board find its fiduciary duties require before taking action on an unsolicited proposal under the no-shop's fiduciary exception? | 9 | 9 | 8 | 9 |
| Does the Material Adverse Effect definition carve out stockholder litigation arising from the merger agreement? | 13 | 8 | 13 | 13 |
| Does the negative interim operating covenant carve out actions required by COVID-19/pandemic measures? | 13 | 8 | 11 | 10 |

## How the run went

In how many cases the program around the model stepped in:

- asked again for a step whose reply could not be used: Agent, 4; Agent, better search, 12; Agent, better search and a written procedure, 8; Agent that always finishes, 15; Agent that weighs every answer, 20
- gave up on that step and asked for the answer: Agent, better search, 2; Agent that always finishes, 3; Agent that weighs every answer, 2
- sent an invalid answer back once: One search, 5; One search, prepared text, 6; Agent, 4; Agent, better search, 4; Agent, better search and a written procedure, 7; Agent that always finishes, 7; Agent that weighs every answer, 10; Whole agreement, no search, 3
- asked for an answer when a ninth tool call was requested: Agent that always finishes, 24; Agent that weighs every answer, 25
- sent back an answer with a quote that is not in the agreement: Agent that weighs every answer, 1
- sent back a weighing that was invalid or left out an answer: Agent that weighs every answer, 1

Repeats, pauses and settings:

- Cases run again after the model service failed them: none.
- Failed calls repeated within a case: none.
- Pauses: none recorded.
- Settings: claude-haiku-5-5, effort medium, claude command line tool 2.1.358, version 2 of the program around the model. Everything was frozen at commit a97d812 before the test.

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

- **Few questions and agreements.** 12 questions and 15 agreements. The result says little about others.
- **One run per case.** The same model can answer differently the next time, so part of every difference is noise.
- **One model.** Only claude-haiku-5-5 was tested.
- **The model may know the answers.** The dataset has been public since January 2023, so it may have been in the training data. All versions share this, but it can raise every score.
- **The written procedure gives a hint.** For five of the questions (form of payment, no-shop liability, ordinary course, Material Adverse Effect wording, fiduciary duties), the notes that "Agent, better search and a written procedure" reads list the most common answer first. The short notes that other versions get were made from these, without the lines that name the answers.
- **Where the notes come from.** They were committed together with the first results on 24 of the test cases, so nothing proves that they were written without knowing those. The 143 other cases had not been run.
- **Extra text in every prompt.** The command line tool adds a few lines of its own, such as the date, the operating system and the email address of the account. They do not depend on the version.
- **Wording of the questions.** Their plain wording is not the lawyers'. It was written for this project.
