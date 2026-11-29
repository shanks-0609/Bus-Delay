# STAGE 4: Drift, retraining, promotion rule, holdout predictions, final findings.yaml

(Context: `00_MASTER_PROMPT.md`. Stages 1-3 are finished. Work on Stage 4 ONLY.)

**Goal:** monitor v1 on `later.csv`, retrain v2, apply the client's promotion rule, predict the holdout file with the champion, finish `findings.yaml`.
**Done when:** `monitoring` in `reports/findings.yaml` has no `null`, MLflow has 2 versions, the right alias holder, and
`predictions/holdout_predictions.csv` has 250 rows.

## Tasks

### 4.1 PSI per numeric column: `src/bus_delay/monitoring.py`
- Function `psi(expected, actual, bins=10)`: build **10 bins from the cleaned train column's quantiles** (use unique edges; open the first/last edge to -inf/+inf),
  compute the share of rows per bin in train (expected) and in later (actual), replace zero shares with a tiny epsilon (for example 1e-4), then
  `PSI = sum((a - e) * ln(a / e))`. State the formula in a docstring.
- Compute it for each numeric column: `route_km, stops, passengers, hour, temp_c, driver_exp_yr`. Use the **cleaned** train and the as-given later.
- `most_drifted_feature` = the column with the largest PSI. Print a sorted table (also note the usual reading: <0.1 small, 0.1-0.25 moderate, >0.25 large).
- Save the table to `reports/psi.csv`.

### 4.2 v1 error per depot on `later.csv`
- Load v1 through the registry alias/version 1 (`models:/mp094-bus-delay-model/1`).
- MAE of v1 on ALL of `later.csv`, separately for `North`, `South`, `East`. `worst_served_group` = the highest MAE. Print a small table, save to `reports/mae_by_group.csv`.
- Write those three numbers using the exact keys `'North'`, `'South'`, `'East'`.

### 4.3 Retrain v2 and compare
- Sort `later.csv` by `date` (ascending; stable sort). First **70%** of rows = `later_train`, last **30%** = `later_check` (use `int(round(0.7*n))` and print the exact split sizes and date ranges).
- v2 = same model family and settings as the v1 champion, trained on **cleaned train + later_train**. Do not train on `later_check`.
- Log v2 as a NEW MLflow run in experiment `mp094-bus-delay`: params `data_sha256` (original train.csv hash), `model_type`, hyper-parameters, `trained_on: train+later70`;
  metrics `mae_check` (v2 on `later_check`) and, in the v1 context, also log a metric `mae_v1_check` in the same run so the comparison is recorded.
  Register it as **version 2** of `mp094-bus-delay-model`.
- Compute `mae_v1_on_check` (v1 on `later_check`) and `mae_v2_on_check` (v2 on the same rows).

### 4.4 The client's promotion rule (apply it exactly, by code)
> **Promote v2 only if `mae_v2_on_check` is at least 10% lower than `mae_v1_on_check`.**

Code: `promote = mae_v2 <= 0.9 * mae_v1`. Print the numbers and the percentage improvement: `(mae_v1 - mae_v2) / mae_v1 * 100`.
- If promote: set alias `champion` to version 2 (`set_registered_model_alias(name, "champion", 2)`), `decision: promote`.
- If not: leave `champion` on version 1, `decision: keep`.
- The decision in `findings.yaml` must follow the rule from the numbers, not from the opinion of the team. Do not tweak v2 to force a promotion.
- Then re-export the CURRENT `@champion` to `models/model.joblib` (so the API serves the champion), and update `tracking.champion_version`
  in `findings.yaml` to the real champion version. Re-run the Stage 3 tests to prove the service still works with that file.

### 4.5 Holdout predictions: `src/bus_delay/predict_holdout.py`
- Load `models:/mp094-bus-delay-model@champion` (the alias) and predict every row of `data/raw/holdout_features.csv`, using ONLY the 8 feature columns.
  Do not clean/alter holdout rows beyond what the pipeline does; do not drop rows.
- Save `predictions/holdout_predictions.csv` with exactly two columns **`record_id,prediction`** and **250 rows**, same order as the input, one per `record_id`, no NaN, no index column.
- Verify by code: row count 250, columns exactly `["record_id","prediction"]`, ids unique and equal to the holdout ids, all predictions finite and in a plausible range (compare with the train target range).

### 4.6 Finish `reports/findings.yaml`
Extend `write_findings.py` so ONE command fills everything from code: `python -m bus_delay.write_findings`.
Required final values: `monitoring.psi` for all six columns, `most_drifted_feature`, `mae_by_group` (3 keys), `worst_served_group`, `mae_v1_on_check`, `mae_v2_on_check`, `decision`,
plus the `tracking` and `data_issues` blocks from earlier stages. Then:
- validate: every key from the original form is still present, no `null` remains except in a `data_issues` item whose `present` is `false`, floats rounded sensibly (4 decimals).
- the file must still be valid YAML (`yaml.safe_load`).
- `reports/findings.yaml` is the only copy the tool reads. Keep the original template keys and their order.

### 4.7 Tests
Add 3 tests with tiny in-test data: PSI is 0 for identical data and bigger for shifted data, the promotion rule function returns promote/keep correctly at the boundary
(exactly 10% lower must promote), and the holdout-file validator catches a wrong column name. Everything runs without CSVs. `pytest -q` green.

### 4.8 Final self-check (run it and print the result)
Write `src/bus_delay/selfcheck.py` (or a `make`-style script) that checks the handbook's section 13 items it can check from files:
README has `G025`, `MP094` and four enrolment numbers; `findings.yaml` has no unexpected nulls; `mlflow.db` exists and `champion` alias is set; 2+ model versions; 3+ runs with `data_sha256`;
holdout file valid; k8s names; `ci.yml` starts with `on:`; `train.csv.dvc` exists. Print PASS/FAIL per line. Then map the result to the 12 marking sections A-L from the master prompt.

## Stage 4 checklist
- [ ] PSI for all 6 numeric columns, `most_drifted_feature` set
- [ ] MAE of v1 per depot zone, `worst_served_group` set
- [ ] v2 trained on train + first 70% of later (by date), registered as version 2
- [ ] Promotion rule applied by code, decision recorded, `champion` alias matches the decision
- [ ] `models/model.joblib` = current champion, API tests still pass
- [ ] `predictions/holdout_predictions.csv` valid (250 rows, `record_id,prediction`)
- [ ] `reports/findings.yaml` complete, valid YAML, original keys kept
- [ ] Self-check script prints all PASS (or lists honest FAILs)
- [ ] `docs/stage_4_summary.md` + `docs/FINAL_VIVA_NOTES.md` (one page per member: what to explain, 10 likely questions, how to change code live, for example "change the PSI bin count", "change the promotion threshold")

## Final hand-off (human actions, the agent cannot do these)
1. Every member commits under their own account and pushes (give the commit plan and the final `git log --format='%an' | sort | uniq -c` check).
2. `dvc push`, then confirm the repo is **public** (open the link in a private window).
3. Check the **green tick** on the Actions tab for the last commit.
4. **Every member fills the submission form separately** (same repo link): https://forms.cloud.microsoft/r/9ZPB1ZzcAK  
   Deadline Sun 29 Nov 2026, 11:59 PM (Timely 3). Grace until Fri 4 Dec, 11:59 PM (Timely 2). The tool grades the last commit made before the LAST member's form time.
5. Prepare for the viva (week of Mon 30 Nov, each member separately).

End with: **"Stage 4 complete. Project ready to submit."**
