# Commands for the evaluation. `just --list` shows them in groups, everyday ones first.
# Commands marked "COSTS MONEY" call paid models through OpenRouter. Those marked "USES YOUR
# CLAUDE ACCOUNT" run through the `claude` command line tool and its subscription.

# Loads API keys and the spending cap from `.env`.
set dotenv-load
set positional-arguments

# list every command
default:
    @just --list

# ── 1. Everyday (free) ──────────────────────────────────────────────────────

# download MAUD, align the expert passages with the agreements, build the case sets
[group('1. Everyday (free)')]
data:
    uv run python -m dealpoint.cli data

# run the offline test suite: no network, no paid models
[group('1. Everyday (free)')]
test:
    uv run pytest -m "not needs_network and not needs_model" -q

# build the search index over the selected agreements (takes several minutes)
[group('1. Everyday (free)')]
index:
    uv run python -m dealpoint.corpus.build_index

# compare the search methods on the development cases, without a language model: just tournament --limit 10
[group('1. Everyday (free)')]
tournament *ARGS:
    uv run python -m dealpoint.eval.tournament "$@"

# compare the search methods using the plain question as the query, on the development cases (needs the index)
[group('1. Everyday (free)')]
plain-search *ARGS:
    uv run python -m dealpoint.eval.plain_search "$@"

# print what a set of runs should cost before you start it: just budget four_arm (or judges, pareto, m7a)
[group('1. Everyday (free)')]
budget SWEEP:
    uv run python -m dealpoint.eval.budget {{SWEEP}}

# ── 2. Run the agent ────────────────────────────────────────────────────────

# COSTS MONEY, or USES YOUR CLAUDE ACCOUNT for claude-... models: answer one case and print the result: just agent --case contract_0__q05 --arm E --model claude-haiku-5-5 (add --fake for a free dry run)
[group('2. Run the agent (costs money)')]
agent *ARGS:
    uv run python -m dealpoint.agent.run "$@"

# `shift 3` drops ARM, MODEL and SET from "$@", so that only the extra options are passed on.
#
# COSTS MONEY, or USES YOUR CLAUDE ACCOUNT for claude-... models: run and score one version: just eval E claude-haiku-5-5 dev --limit 5 (add --fake for a free dry run)
[group('2. Run the agent (costs money)')]
eval ARM MODEL SET *ARGS:
    shift 3 && uv run python -m dealpoint.eval.run --arm {{ARM}} --model {{MODEL}} --set {{SET}} "$@"

# COSTS MONEY: check the whole path on three development cases; --send only uploads a saved run to Braintrust
[group('2. Run the agent (costs money)')]
smoke *ARGS:
    uv run python -m dealpoint.eval.smoke "$@"

# USES YOUR CLAUDE ACCOUNT with --yes: have a model write the search text of version A1, once: just write-queries --model claude-haiku-5-5 (without --yes, prints the estimate)
[group('2. Run the agent (costs money)')]
write-queries *ARGS:
    uv run python -m dealpoint.eval.query_writer "$@"

# USES YOUR CLAUDE ACCOUNT: the final comparison of all versions: just final dev, then freeze (free), then test. Plan: docs/next-run.md
[group('2. Run the agent (costs money)')]
final *ARGS:
    uv run python -m dealpoint.eval.final_sweep "$@"

# print what a stage of the final comparison should use, from the finished development run: just final-usage test (free)
[group('1. Everyday (free)')]
final-usage STAGE:
    uv run python -m dealpoint.eval.final_sweep {{STAGE}} --usage

# ── 3. Rebuild saved files ─────────────────────────────────────────────────

# rebuild the earlier comparison of four versions, and its table in docs/results-earlier.md
[group('3. Rebuild reports and saved files (free)')]
report:
    uv run python -m dealpoint.eval.report

# rebuild the report of the final comparison: just final-report test (or dev; --preview for an unfinished run, --readme for the tables and chart in the README and docs/evaluation.md)
[group('3. Rebuild reports and saved files (free)')]
final-report *ARGS:
    uv run python -m dealpoint.eval.final_report "$@"

# rebuild the human-scoring package and the report on the model judges
[group('3. Rebuild reports and saved files (free)')]
calibration:
    uv run python -m dealpoint.eval.calibration

# rebuild the model cost and quality report, its chart, and its table in docs/results-earlier.md
[group('3. Rebuild reports and saved files (free)')]
pareto-report:
    uv run python -m dealpoint.eval.pareto_report

# re-measure the search methods with LlamaIndex and rebuild that report (needs the rag-lab extra and the index)
[group('3. Rebuild reports and saved files (free)')]
li-rag-eval *ARGS:
    uv run python -m dealpoint.rag_lab.report "$@"

# regenerate the frozen test subset, data/eval/test_subset_v1.json
[group('3. Rebuild reports and saved files (free)')]
subset:
    uv run python -m dealpoint.eval.subset

# ── 4. Repeat the earlier evaluations ─────────────────────────────────────

# COSTS MONEY: the original comparison of the four agent versions, starting with a small trial
[group('4. Repeat the earlier evaluations (costs money)')]
sweep-m4 *ARGS:
    uv run python -m dealpoint.eval.four_arm_sweep "$@"

# COSTS MONEY: the repeat comparison, made after fixing how runs failed; keeps the original files
[group('4. Repeat the earlier evaluations (costs money)')]
sweep-m4-1 *ARGS:
    uv run python -m dealpoint.eval.four_arm_sweep --v2 "$@"

# COSTS MONEY: re-run a few cases that failed in the original comparison, to check the fixes (free with --before-only)
[group('4. Repeat the earlier evaluations (costs money)')]
probe-m4-1 *ARGS:
    uv run python -m dealpoint.eval.probe_m4_1 "$@"

# COSTS MONEY: check that the model judges work, then have them score the frozen sample
[group('4. Repeat the earlier evaluations (costs money)')]
judge *ARGS:
    uv run python -m dealpoint.eval.judge_run "$@"

# COSTS MONEY: check on two cases that each candidate model can use the tools (free with --dry-run)
[group('4. Repeat the earlier evaluations (costs money)')]
pareto-slate *ARGS:
    uv run python -m dealpoint.eval.pareto_slate "$@"

# COSTS MONEY: run agent version D with each candidate model (free with --dry-run)
[group('4. Repeat the earlier evaluations (costs money)')]
pareto-sweep *ARGS:
    uv run python -m dealpoint.eval.pareto_sweep "$@"

# COSTS MONEY: generate the synthetic search questions (needs the rag-lab extra)
[group('4. Repeat the earlier evaluations (costs money)')]
synth-queries *ARGS:
    uv run python -m dealpoint.rag_lab.synthetic "$@"

# COSTS MONEY: score the judged sample a second way, with DeepEval (needs the deepeval extra)
[group('4. Repeat the earlier evaluations (costs money)')]
deepeval-crosscheck *ARGS:
    uv run python -m dealpoint.eval.deepeval_adapter "$@"

# ── 5. Braintrust ───────────────────────────────────────────────────────────
# These need BRAINTRUST_API_KEY. They call no models.

# upload the saved datasets, results and traces to Braintrust; safe to repeat
[group('5. Braintrust (needs an account)')]
braintrust-sync *ARGS:
    uv run python -m dealpoint.eval.braintrust_sync "$@"

# run the six saved Braintrust queries and rewrite docs/braintrust-queries.md
[group('5. Braintrust (needs an account)')]
btql *ARGS:
    uv run python -m dealpoint.eval.btql "$@"

# ── 6. Tests for one part of the project ────────────────────────────────────
# Offline and free. `just test` runs all of these.

# tests for the data: parsing, alignment and case sets
[group('6. Tests by part (free)')]
gate-m0:
    uv run pytest -m "gate_m0 and not needs_network and not needs_model" -q

# tests for the agent, its tools and the search index
[group('6. Tests by part (free)')]
gate-m1:
    uv run pytest -m "gate_m1 and not needs_network and not needs_model" -q

# tests for scoring, spending limits and the Braintrust upload
[group('6. Tests by part (free)')]
gate-m2:
    uv run pytest -m "gate_m2 and not needs_network and not needs_model" -q

# tests for the search methods and their comparison
[group('6. Tests by part (free)')]
gate-m3:
    uv run pytest -m "gate_m3 and not needs_network and not needs_model" -q

# tests for the comparison of the four agent versions
[group('6. Tests by part (free)')]
gate-m4:
    uv run pytest -m "gate_m4 and not needs_network and not needs_model" -q

# tests for the model judges and the human-scoring package
[group('6. Tests by part (free)')]
gate-m5:
    uv run pytest -m "gate_m5 and not needs_network and not needs_model" -q

# tests for the model cost and quality comparison
[group('6. Tests by part (free)')]
gate-m6:
    uv run pytest -m "gate_m6 and not needs_network and not needs_model" -q

# tests for the LlamaIndex, DeepEval and Braintrust work
[group('6. Tests by part (free)')]
gate-m7:
    uv run pytest -m "gate_m7 and not needs_network and not needs_model" -q
