Alpha Jungle (LLM + MCTS) — CSI300 run1 export
================================================

Source run: mcts-llm-alpha/results/paper_csi300/run1 (run id mcts-20261025-190653,
finished 2026-10-25T20:05Z), code at commit faa0faa of this repository.
Everything in factors.csv and sample_values.parquet was written by export_factors.py
from the frozen run outputs; nothing was copied by hand.

Files
-----
factors.csv            66 rows, one per search-tree node (13 admitted, 53 not).
engine/                Verbatim copies of the code that turns a formula into values:
                         dsl.py            parser, operator table, to_qlib() translation
                         qlib_evaluator.py Qlib loading, custom Tanh/Sin/Cos, label
                         protocol.py       RankIC / RankIR / turnover / admission rules
                       (qlib_evaluator.py uses package-relative imports; it is here
                       for reference, export_factors.py shows a standalone setup.)
config/                paper_csi300.yaml  the config file as written
                       run_manifest.json  the configuration actually in effect, as
                                          recorded by the run, plus run statistics
sample_values.parquet  Raw factor values for 3 admitted nodes, 2020-01-02..2020-03-31.
export_factors.py      Regenerates factors.csv (and --samples the parquet file).

factors.csv columns
-------------------
node_id           0..65, order of nodes in search_trees.json (grouped by tree)
tree_id           0..11
parent_id         node_id of the parent; empty for a tree root
expression        formula as stored by the run (paper operator syntax)
admitted          1 = entered the effective alpha repository
train_ic          RankIC recorded by the run (see train_ic_type)
train_ic_type     RankIC, 10-day forward close-to-close return, CSI300, 2011-01-01..2020-12-31
iteration         1..66, order in which the surviving nodes were generated
qlib_expression   the exact Qlib expression that was evaluated (to_qlib(expression))
extra columns     train_pearson_ic, train_rank_ir, train_turnover, dimension (the
                  refinement dimension that produced the node), node_label (T<tree>-V<n>),
                  attempt_id and created_at_utc (link back to the run's ledger)

How a formula is computed
-------------------------
The formulas use the paper's operator names, not Qlib's. The qlib_expression column
is the translation that was actually evaluated with Qlib 0.9.7 (qlib/data/ops.py),
plus three custom element-wise operators Tanh, Sin, Cos (numpy tanh/sin/cos).
So: Qlib 0.9.7 + those three operators reproduces every value.

All operators work on one stock's time series. There is no cross-sectional operator.
  Rank(x,t)         TIME-SERIES percentile rank of today's x within its last t values,
                    in (0,1]; pandas rolling(t).rank(pct=True), ties averaged
  Corr(x,y,t)       rolling Pearson correlation; NaN where either side's rolling std ~ 0
  Cov(x,y,t)        rolling covariance
  Ma/Med/Sum/Std/Max/Min(x,t)   Qlib Mean/Med/Sum/Std(ddof=1)/Max/Min
  Delay(x,t)        Ref(x,t)          value t trading days ago
  Diff(x,t)         Delta(x,t)        x - Ref(x,t)
  Pct(x,t)          x / Ref(x,t) - 1
  Zscore(x,t)       (x - Mean(x,t)) / Std(x,t)
  Vari(x,t)         Std(x,t) / Mean(x,t)
  Autocorr(x,t,n)   Corr(x, Ref(x,n), t)
  Greater/Less      Gt/Lt (1 or 0)
  -x                (0 - x)
Every Qlib rolling window uses min_periods=1, so a window that is not yet full still
produces a value (only matters for newly listed stocks).
Qlib loads the history needed before the start date, so 2011-01-04 values use 2010 data.

Evaluation: factor and label are date x stock matrices; inf becomes NaN. RankIC is the
mean over dates of the cross-sectional Spearman correlation with
Ref($close,-10)/$close - 1 (dates with fewer than 10 stocks dropped). No neutralisation,
winsorising or standardisation is applied to the factor before the IC.

Data
----
Not Qlib's official cn_data. A separately downloaded Qlib bin dataset at
C:\Users\27898\.qlib\qlib_data\cn_data_2024 (its fields — adjclose, amount, factor,
change, vwap — match the community investment_data release; the exact source was not
recorded). Universe csi300 with point-in-time membership, 765 stocks over 2011-01-04..2024-11-29.

Price adjustment (checked on SH600519): $open/$high/$low/$close/$vwap = raw price x $factor,
and $factor rises over time, i.e. back-adjusted (后复权) prices divided by one constant per
stock ($adjclose / $close is constant). $volume = raw volume / $factor, adjusted in step.
Back- and forward-adjusted series differ only by a per-stock constant, which every formula
here is invariant to (Pct, Corr, Rank, Zscore, ratios), so either works; unadjusted prices
or unadjusted volume would differ around ex-dividend dates.

Fields the search could use: $open $high $low $close $volume $vwap (config data.fields).
The dataset also has amount, factor, adjclose and change, but they were not exposed.
No turnover-rate or fundamental fields.

Dates
-----
Mining and admission used ONLY 2011-01-01..2020-12-31. Every metric the search saw,
including the admission checks, came from market.measure(formula, "train")
(mcts/search.py:326). The last 10 training dates have their labels set to NaN, so no
2021 price enters a training label. The test period 2021-01-01..2024-11-30 was read once,
after the search had finished, to add test columns to final_alphas_top*.csv; it did not
influence which nodes were generated or admitted.
Caveats: an earlier development run (verify/run2: train 2011-2018, test 2019-2020.09) was
inspected before this run was configured, and the LLM's pretraining knowledge is not
controlled. No 2021+ data reached this run's search.

Run
---
LLM          Qwen/Qwen3.8-27B-FP8 (served at neuroii.com), thinking enabled except for the
             refinement and summary roles; temperatures in config/run_manifest.json
Search       66 nodes in 12 trees (tree_id 0..11), budget 3 per tree +1 per tree,
             UCT c = 1, dimension temperature 1, random seed 0
Admission    RankIC >= 0.015, RankIR >= 0.3, turnover <= 1.6, max |corr| with repository < 0.8
             (relative-rank rule only from 20 repository alphas, never reached here)
Each node's formula is the best of 3 parameter settings the LLM proposed for one symbolic
form; the ~290 individual parameter trials and 8 validation failures are only in the run's
ledger (mcts-llm-alpha/results/paper_csi300/ledger.jsonl, not committed).
The run was resumed from checkpoint after interruptions; 5 nodes generated before a
rollback are not in the final tree and not in factors.csv, so iteration counts the 66
surviving nodes.

Known gaps
----------
- engine/qlib_evaluator.py and experiment.py were edited on 2026-10-26, after the run, to
  add a region argument for a US config. The CN code path should be unchanged, but the
  current code has not been re-run against all recorded train_ic values.
- sample_values.parquet was computed on 2026-12-13 with this engine from the same data
  directory: node_id 46 (T9-V1), 47 (T9-V2), 27 (T5-V4), 300 stocks x 58 days each,
  long format (node_id, expression, datetime, instrument, value), raw Qlib output.
