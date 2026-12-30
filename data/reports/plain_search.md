# Search from the plain question

How often one of the first five results overlaps the lawyers' passage by 50 characters or more, on 58 development cases from 5 agreements. The query is the question as a user would ask it. The last two columns repeat [tournament.md](tournament.md) for comparison.

## No prepared search text

| Search method | plain question | same, first 10 | prepared search text | dataset label |
|---|---|---|---|---|
| By meaning | 39 of 58 (67%) | 67% | 81% | 28% |
| By keyword | 42 of 58 (72%) | 83% | 86% | 33% |
| Both combined | 42 of 58 (72%) | 86% | 91% | 28% |
| Both combined, then reranked | 45 of 58 (78%) | 88% | 91% | 41% |

Queries written by a model are not measured yet: `just write-queries` costs money.

## With prepared search text added

These add three queries that were prepared for each question in advance, so they do not show how well search works on a new question.

| Search method | plain question | same, first 10 | prepared search text | dataset label |
|---|---|---|---|---|
| Combined, with three prepared queries added | 49 of 58 (84%) | 90% | 83% | 83% |
| The same, then reranked | 45 of 58 (78%) | 90% | 88% | 59% |

## By question

Cases found in the first five results, combined search and combined then reranked.

| Question | combined | reranked |
|---|---|---|
| What form of consideration do target stockholders receive in the merger? | 3 of 5 | 3 of 5 |
| What standard governs the target's liability for a no-shop breach committed by its non-officer/director representatives? | 0 of 5 | 2 of 5 |
| How long does the acquirer have to match a competing offer before the target board may change its recommendation? | 4 of 5 | 4 of 5 |
| What efforts standard governs the target's ordinary-course-of-business covenant? | 4 of 5 | 5 of 5 |
| Does the agreement's definition of Knowledge include constructive knowledge? | 4 of 5 | 3 of 5 |
| What forward-looking standard does the Material Adverse Effect definition use (e.g. 'would' vs 'could' reasonably be expected to)? | 5 of 5 | 4 of 5 |
| What percentage-of-assets threshold does the Superior Proposal definition require for an asset-deal alternative? | 5 of 5 | 5 of 5 |
| Does the Intervening Event definition require the event to be unknown, or its consequences unknown, as of signing? | 4 of 5 | 4 of 5 |
| During the tail period, must an acquisition proposal have been publicly disclosed or made known to trigger the termination fee? | 5 of 5 | 5 of 5 |
| What standard must the target board find its fiduciary duties require before taking action on an unsolicited proposal under the no-shop's fiduciary exception? | 1 of 3 | 3 of 3 |
| Does the Material Adverse Effect definition carve out stockholder litigation arising from the merger agreement? | 5 of 5 | 5 of 5 |
| Does the negative interim operating covenant carve out actions required by COVID-19/pandemic measures? | 2 of 5 | 2 of 5 |
