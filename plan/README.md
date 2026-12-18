# The 19 Sep experiment plan

- [registry.json](registry.json): all 110 experiment records (75 individual + 35 combinations), their prerequisites, and the 117 staged checks (227 run slots in total), plus the 33 completion checks.
- [experiment_matrix.json](experiment_matrix.json): fixed settings for each planned run (seed 42, fold hashes, budgets of 1 epoch for smoke tests, 10 for screens, 50 / 80 for full runs). Entries that depended on earlier results are marked not runnable until those results exist.

What happened to each item is in [docs/3-plan-vs-what-was-done.md](../docs/3-plan-vs-what-was-done.md).

## Written plans

The files in [execution/](execution/) are the plans and the tracker from 19 and 20 Sep, kept as they were:

- `Hyperspectral_5_Day_Experiment_Roadmap.md`: the full 5-day plan.
- `EXECUTION_PLAN.md` and `TOP10_EXECUTION.md`: how to run it, then the shorter top-10 list.
- `experiment_state.json`: the tracker file.
- `REPORT_2026-09-19.md`: an early automatic report. It shows 0 items complete because it was made before the results came in.

Most of the plan did not run. See [docs/3-plan-vs-what-was-done.md](../docs/3-plan-vs-what-was-done.md) for the real status.
