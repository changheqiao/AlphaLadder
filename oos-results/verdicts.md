| rule | outcome | numbers |
|---|---|---|
| `signal` | support | mean_bps +3.1, t +4.21 |
| `beats_ten_factors` | undecided | t +0.786, conditions_above +0.765, rank_ic_difference -0.00239, agents_bps +3.1, reference_bps +4.42 |
| `beats_brute_32` | undecided | t -0.356, conditions_above +0.353, rank_ic_difference +0.00981, agents_bps +3.1, reference_bps +5.22 |
| `four_beat_one` | support | pairs 18, pairs_up 13, difference_bps +1.03, t +1.85, rank_ic_difference +0.0044 |
| `ranking` | support | spearman +0.457, conditions 34 |
| `ledger_l2` | undecided | pairs 3, pairs_up 3, difference_bps +1.09, t +0.945, rank_ic_difference +0.0285 |
| `ledger_l0` | undecided | pairs 3, pairs_up 1, difference_bps -0.152, t -0.17, rank_ic_difference +0.00212 |
| `roles` | undecided | pairs 3, pairs_up 1, difference_bps -2.89, t -0.848, rank_ic_difference -0.0458 |

Kept 86% of the development PnL (one standard error is 20%): very good. 3.10 bps a day before costs against 3.62; it would pay 1 bp a side.

| set | bps a day | IC | rank IC | share of oracle |
|---|---:|---:|---:|---:|
| oracle | 73.52 | 1.000 | 1.000 | 100.0% |
| best condition on development: S6a gpt-6.2-sol L2 4 | 3.61 | 0.023 | 0.025 | 4.9% |
| union-all | 5.26 | 0.060 | 0.054 | 7.2% |
| union-32 | 5.71 | 0.056 | 0.049 | 7.8% |
| brute-all | 2.77 | 0.022 | 0.025 | 3.8% |
| brute-32 | 5.22 | 0.043 | 0.025 | 7.1% |
| ten_factors | 4.42 | 0.033 | 0.037 | 6.0% |
| zero | 0.00 |  | 0.010 | 0.0% |

Common beliefs on this window:

| belief | pairs | benefit | at most | label |
|---|---:|---:|---:|---|
| four agents beat one at equal tokens | 9 | -0.06 | +1.87 | unclear (seen on development) |
| two agents beat one at equal tokens | 9 | +0.18 | +1.85 | unclear (seen on development) |
| seeing the team's factor library helps | 9 | -0.73 | +0.26 | no_worthwhile_benefit (seen on development) |
| a message board helps | 9 | -0.51 | +0.39 | no_worthwhile_benefit (seen on development) |
| sharing helps, at step 5's settings | 3 | -1.24 | +1.81 | unclear |
| a record of failures and a novelty gate help | 3 | +1.09 | +3.58 | unclear |
| ledger collaboration beats working alone | 3 | -0.15 | +2.40 | unclear |
| a dedicated critic helps | 3 | -0.07 | +1.89 | unclear (seen on development) |
| giving researchers papers to read helps | 3 | -1.76 | +0.62 | no_worthwhile_benefit (seen on development) |
| splitting roles into a lead and engineers beats free researchers with the same papers | 3 | -1.13 | +5.08 | unclear (seen on development) |
| more tokens help at a fixed team size | 6 | +0.57 | +1.95 | unclear |
| assigning each agent a research direction helps | 0 | | | unclear (cells missing) |
| a team of two models beats the same team on GPT alone | 3 | -1.64 | +1.39 | leans down |
| a team of two models beats the same team on Opus alone | 3 | -0.43 | +2.20 | unclear |
| check: four agents with four budgets against one (must read helps) | 18 | +1.03 | +1.95 | helps (seen on development) |
| check: the same design rerun (must not read helps) | 3 | +0.81 | +4.04 | unclear (seen on development) |
| check: the same design rerun a second time, step 6d's round A against E3 (must not read helps) | 3 | -1.38 | +0.85 | leans down |


| belief | development | this window | together |
|---|---|---|---|
| four agents beat one at equal tokens | unclear (seen) | unclear | unclear |
| two agents beat one at equal tokens | unclear (seen) | unclear | unclear |
| seeing the team's factor library helps | unclear (seen) | no_worthwhile_benefit | not_worth_it: held_out_only |
| a message board helps | no_worthwhile_benefit (seen) | no_worthwhile_benefit | not_worth_it: both |
| sharing helps, at step 5's settings | leans up | unclear | leans_useful: development_only |
| a record of failures and a novelty gate help | no_worthwhile_benefit | unclear | not_worth_it: development_only |
| ledger collaboration beats working alone | leans down | unclear | leans_against: development_only |
| a dedicated critic helps | unclear (seen) | unclear | unclear |
| giving researchers papers to read helps | unclear (seen) | no_worthwhile_benefit | not_worth_it: held_out_only |
| splitting roles into a lead and engineers beats free researchers with the same papers | hurts (seen) | unclear | not_worth_it: development_only |
| more tokens help at a fixed team size | leans up | unclear | leans_useful: development_only |
| assigning each agent a research direction helps | unclear | unclear | unclear |
| a team of two models beats the same team on GPT alone | unclear | leans down | leans_against: held_out_only |
| a team of two models beats the same team on Opus alone | leans up | unclear | leans_useful: development_only |
