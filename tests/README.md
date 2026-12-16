# Harness checks

`make test` covers the development-side checks from DESIGN.md on fixed simulated
markets and a small store in the native export format.

- T1 runs a factor against a deliberately leaky parent-side window and checks that the
  perturbation test refuses it. The static tests reject direct file, network and
  interpreter access calls.
- T2 runs an oracle through the trusted model and portfolio path.
- T3 runs all three structures at N=1, 2 and 8 and replays their library and final set.
- T4 and T5 compare cold, cached and recomputed evaluations and factor values.
- T6 checks worker deadlines, oversized selections, trial budget reservations and the
  cost of a cutoff provider process using a scripted executable.
- T7 checks session permissions, transcript flags and the sealed worker file probe.
  The actual data placement on the agent host needs to be verified there.
- T8 checks the portfolio by hand and the four baseline paths on simulated data.
- T9 checks manifest-based publication, refusal of a second publication and equality
  with CV on an identical split. The real deployment on the scoring host needs its own rehearsal.

The pipeline checks also exercise a notebook-defined function, the separate human
ledger and development-loader refusal of the sealed split.

## Guards deliberately broken (DESIGN §8)

Each guard was removed once by hand and the suite was rerun; every break was caught
(2026-11-25 review).

| Guard removed | Caught by |
|---|---|
| perturbation comparison in `runner.run` | `test_t1_dayview_cutoff_and_perturbation` |
| PnL sign flipped in `portfolio.score_day` | `test_t2_oracle`, `test_t8_portfolio_and_baselines` |
| "only the lead may select" check | `test_t6_t7_caps_and_permissions` |
| `independent` researchers see the whole library | `test_t6_t7_caps_and_permissions` |
| file rules dropped from the sandbox profile | `test_t1_sandbox_blocks_worker_store_access` |
| workdirs placed inside the trial directory | `test_workdirs_live_outside_the_trial` |
| session loop ignores the budget left | `test_research_sessions_loop_until_budget_is_spent` |
| empty final set accepted | `test_t6_t7_caps_and_permissions` |
| pool diagnostic allowed to return an empty set | `test_pool_diagnostic_picks_a_factor_even_when_all_scores_are_negative` |
| 15:00 price check never fails | `test_native_mmap_membership_and_clock` |
| fix-arm attempts counted per session instead of per agent and round | `test_attempts_count_across_sessions_of_one_round` |

Not covered here, because they need the hosts: data placement on the agent host and the scoring host, agent CLI
authentication with `HOME` set to the workdir, and Codex reaching the broker from its sandbox.

## Team-scaling protocol v2 (`tests/test_protocol_v2.py`)

| Guard removed | Caught by |
|---|---|
| directions assigned by agent number instead of the seeded draw | `test_briefs_do_not_depend_on_team_size` |
| agent number and team size added to the brief | `test_briefs_do_not_depend_on_team_size` |
| continuation ignores the budget left | `test_token_team_continues_until_budget_or_idle` |
| Claude usage counted per streamed block instead of per message | `test_metered_claude_interrupts_from_stream_usage` |

## Team-scaling protocol v3 (`tests/test_protocol_v3.py`)

Each guard was broken once by a script and the v3 tests rerun; every break was caught
(2026-11-26).

| Guard removed | Caught by |
|---|---|
| cached input counted at full weight despite `--cached-weight` | `test_weight_one_is_the_v21_count_and_a_low_weight_discounts_cache_reads` |
| a nomination locks the session again | `test_nominations_can_be_replaced_and_the_latest_counts` |
| team-union pool built from nominated factors only | `test_team_union_selection_considers_unnominated_factors` |
| near-copies not skipped when building the pool | `test_team_pool_keeps_distinct_unnominated_factors_and_caps` |
| similarity fields dropped from submit results | `test_results_name_the_closest_baseline_and_own_factors` |
| a session stopped by the session cap is not continued | `test_a_capped_session_continues_with_the_remaining_budget` |
| `qr-python` runs not counted as scratch analyses | `test_audit_counts_qr_python_runs` |
| `qr-quick` samples different days from `research.sample_days` | `test_research_helper_matches_quick_on_the_same_days` |

## Claude session isolation (`tests/test_session_sandbox.py`, `tests/test_claude_exec.py`)

Each guard was broken once by a script; every break was caught.

| Guard removed | Caught by |
|---|---|
| `(deny signal)` dropped from the session profile | `test_signals_do_not_leave_the_session` |
| protected paths readable from the session | `test_protected_paths_are_unreachable_and_the_workdir_works` |
| `--disallowedTools` for pkill and killall dropped | `test_cli_refuses_pkill_and_killall`, `test_metered_claude_counts_guard_hits_and_api_errors` |
| CLI started without the sandbox prefix | `test_both_claude_adapters_start_the_cli_inside_the_sandbox` |
| spawn retry removed (a missing CLI behind sandbox-exec exits 71) | `test_spawn_waits_out_a_missing_cli_behind_sandbox_exec` |
| sandbox refusals not counted | `test_metered_claude_counts_guard_hits_and_api_errors` |
| an HTTP 403 API error not classed as infrastructure | `test_metered_claude_counts_guard_hits_and_api_errors` |
| breaker never treats a failure as infrastructure | `test_breaker_waits_for_a_passing_probe_and_classifies_failures` |
| workdir archive copies files of any size | `test_workdir_archive_lists_large_files_instead_of_copying_them` |

## Running safely at any team size (`tests/test_scale_harness.py`, `tests/test_watchdog.py`)

Fake agents run logical teams of 1, 2, 4, 8 and 16 on 2 active agents, firing long-window factors
without waiting. Each guard was broken once by a script; every break was caught (2026-11-26).

| Guard removed | Caught by |
|---|---|
| factor limit measured in wall time instead of CPU time | `test_factor_limit_counts_cpu_time_not_machine_load` |
| scoring admission (per-agent and trial caps) disabled | `test_logical_team_sizes_run_on_fixed_concurrency_with_bounded_queues`, `test_scoring_admission_refuses_beyond_the_caps_without_counting_a_try` |
| all agents of a team run at once | `test_logical_team_sizes_run_on_fixed_concurrency_with_bounded_queues` |
| an agent's memory hog never killed | `test_a_real_memory_hog_is_killed`, `test_an_agent_over_its_hard_limit_loses_its_largest_process_not_the_cli` |
| host memory pressure never pauses scoring | `test_host_pressure_pauses_scoring_and_resumes_after_it_holds` |
| a full workdir never blocks scoring | `test_a_full_workdir_blocks_that_agents_scoring_until_cleaned` |
| spend ledger reads a session's first usage line, not its running total | `test_spend_ledger_rebuilds_from_disk_and_prior_experiments_skip_and_count` |
| tool waits without a deadline | `test_tools_return_before_agent_clis_give_up` |

Each team size also checks that a fresh evaluator with an empty cache reproduces the final set's
daily CV exactly, and that the event log replays to the same library and final set.
| a host pause that never clears does not end the cell | `test_a_pause_that_never_clears_ends_the_cell_as_host_pressure` |
| `--prior` skips cells run on other infrastructure | `test_prior_cells_are_skipped_only_on_the_same_infrastructure` |
| spend cap never checked | `test_the_spend_cap_stops_before_a_cell_that_could_pass_it` |
| free disk never checked | `test_low_disk_stops_the_sweep` |
| an infrastructure failure is not rerun | `test_an_infrastructure_failure_pauses_probes_and_reruns_the_cell` |
| busy refusals not counted per cell | `test_logical_team_sizes_run_on_fixed_concurrency_with_bounded_queues` |

`tests/test_sweep_launcher.py` drives `token_sweep.run` end to end with a fake adapter, so every
launcher branch (rerun, spend cap, disk, `--prior`) has executed at least once.
| writes to the shared temp root, /tmp, home and data allowed | `test_agents_can_write_only_their_own_workdir_and_cannot_pass_files` |
| all agents share one `$TMPDIR` | `test_each_agent_gets_its_own_temp_directory` |
| Claude adapters started without write confinement | `test_both_claude_adapters_start_the_cli_inside_the_sandbox`, `test_the_older_claude_adapter_is_sandboxed_too` |

## Rounds (`tests/test_rounds.py`)

| Guard removed | Caught by |
|---|---|
| unspent round budget not carried forward | `test_unspent_round_budget_carries_forward` |
| the meter ignores a session's soft target | `test_soft_target_stops_a_session_without_the_reserve` |
| factors from earlier rounds not nominable | `test_own_factors_from_earlier_rounds_stay_usable` |
| earlier rounds missing from `my_factors` | `test_own_factors_from_earlier_rounds_stay_usable` |

## Shared designs (`tests/test_collaboration.py`)

| Guard removed | Caught by |
|---|---|
| a teammate's current-round factor can be evaluated | `test_a_teammates_work_in_the_current_round_is_invisible_everywhere` |
| authors shown by agent ID | `test_teammates_are_anonymous_and_the_brief_does_not_reveal_team_size` |
| the digest not capped | `test_the_digest_has_a_fixed_size` |
| no marginal score | `test_marginal_score_is_against_the_round_start_best_set` |
| marginal measured against another set than the round's base | `test_marginal_score_is_against_the_round_start_best_set` |

`test_results_do_not_depend_on_order_or_concurrency` runs one scripted team with 1, 2 and 3 agents
active at once and requires identical digests and scores.
| board posts visible in the round they were written | `test_board_posts_reach_teammates_only_from_the_next_round` |
| post authors shown by agent ID | `test_board_posts_reach_teammates_only_from_the_next_round` |
| no per-round post cap | `test_board_rules` |
| post kind not required | `test_board_rules` |
| cross-agent `--builds-on` not counted | `test_building_on_a_teammates_factor_is_counted` |
| Codex or Claude adapter ignores the session's soft target | `test_codex_exec_stops_at_a_soft_target`, `test_metered_claude_stops_at_a_soft_target` |
| a timeout after real work voids the cell | `test_a_timeout_after_real_work_is_a_valid_round_end` |
| `my_factors` not capped | `test_continuation_brief_lists_a_capped_number_of_own_factors` |
| the round plan ignores the meter's reserve | `test_session_cap_plans_that_cannot_be_spent_are_refused` |

## Read guard (`tests/test_read_guard.py`, `--protect`)

| Guard removed | Caught by |
|---|---|
| protected path dropped from the session sandbox | `test_a_broken_sandbox_or_a_probe_that_never_ran_stops_the_start` |
| probe never runs under the launch path | `test_a_broken_sandbox_or_a_probe_that_never_ran_stops_the_start`, `test_protect_reaches_every_session_and_leaves_the_run_identity_alone` |
| control check dropped (a blocked-everything sandbox passes) | `test_a_blocked_control_stops_the_start` |
| account that can read the lake accepted without the override | `test_an_account_that_can_read_the_lake_needs_the_explicit_override` |
| typo, or a path over the development store, run output or harness | `test_protect_paths_refuse_typos_and_overlaps` |
| Codex probe run outside `codex exec`, or Codex not honouring its deny map | `test_the_codex_probe_goes_through_codex_exec_with_the_session_deny_map` (stand-in CLI) |
| `--protect` not passed to the sessions | `test_protect_reaches_every_session_and_leaves_the_run_identity_alone` |
| `--protect` not passed to the factor workers' sandbox | `test_factor_workers_cannot_read_protected_paths_either` (the start probe of the factor sandbox) |
| run identity changed for runs without `--protect` | `test_without_protect_the_run_identity_is_unchanged` |

## L3 trial ledger (`tests/test_ledger.py`)

| Guard removed | Caught by |
|---|---|
| novelty gate off | `test_every_submission_is_recorded_with_a_rule_verdict_and_near_copies_are_refused` |
| refused submissions left out of the ledger | `test_every_submission_is_recorded_with_a_rule_verdict_and_near_copies_are_refused` |
| author shown in records | `test_records_follow_the_snapshot_rule_and_are_anonymous` |
| `--hypothesis` / `--family` not required | `test_a_submission_without_hypothesis_or_family_is_refused` |
| digest size depends on the records | `test_the_ledger_digest_has_a_fixed_size_whatever_the_team` |
| verdict not by the fixed rule | `test_the_verdict_rule_on_fixed_numbers` |
| same-round near-copies not marked | `test_same_round_near_copies_are_marked_at_round_close` |
| L0 to L2 prompt or constants changed | `test_earlier_designs_keep_their_prompt_and_constants` |

## L4 reviewer (`tests/test_review_team.py`)

| Guard removed | Caught by |
|---|---|
| partial review accepted | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |
| veto of a factor reviewed ok | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |
| veto cap removed | `test_review_rules_directly` |
| vetoes ignored by the best set and selection | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |
| a researcher may review | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |
| an unreviewed queue passes | `test_an_unreviewed_queue_fails_the_cell` |
| reviews not shown to researchers | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |
| reviewer sees authors | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |
| no-veto set not kept for the OOS | `test_the_reviewer_reviews_every_queued_factor_and_vetoes_leave_the_team_set` |

## L5 lead and engineers (`tests/test_lead_team.py`)

| Guard removed | Caught by |
|---|---|
| engineer may submit without its own card | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| proposal before reflection | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| reflection may skip failed cards | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| `learns_from` not required | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| card source not checked against the reading list | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| an engineer may propose | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| the lead's pick ignored | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| card result not from the ledger | `test_the_loop_runs_lead_engineers_lead_with_every_rule_in_code` |
| card assignment not seeded | `test_lead_team_results_do_not_depend_on_order_or_concurrency` |
| a lead without valid cards does not fail the cell | `test_without_valid_cards_the_cell_fails_before_engineers_spend` |
| lead sees authors, or engineers see their own ID | `test_the_lead_sees_only_closed_rounds_and_anonymous_authors` |
| lead sees a stale best set | `test_the_lead_sees_only_closed_rounds_and_anonymous_authors` |
| a seat's timeout after its output fails the cell | `test_a_seat_timeout_after_its_output_is_a_valid_end`, `test_a_reviewer_timeout_after_its_review_is_a_valid_end` |
| `--selection nominations` with a seat design (vetoes skipped) | `test_nominations_selection_is_refused_with_seats` |
| a seat stops at its first output, or keeps going while idle, or cannot replace its pick | `test_the_lead_spends_its_share_while_it_keeps_working` |

## The lead's reading list (`<data>/qr-reading`)

| Guard removed | Caught by |
|---|---|
| the reading folder not hidden from sessions of other designs | `test_the_reading_folder_is_hidden_from_every_session_in_other_designs` |
| a folder inside the data readable by a session (sandbox) | `test_a_folder_inside_the_data_is_hidden_while_the_data_stays_readable` |
| L5 not defaulting to `<data>/qr-reading` | `test_the_sweep_launcher_runs_and_records_a_lead_team` |

## L5 v2 programmes and the reading control (`tests/test_lead_team_v2.py`)

Each guard below was broken on purpose (on a copy of the repository) and the named test failed.

| Guard removed | Caught by |
|---|---|
| more than 3 submissions a test | `test_the_work_is_counted_by_code` |
| tests out of the lead's order | `test_the_work_is_counted_by_code` |
| an extension before the card's tests are closed | `test_the_work_is_counted_by_code` |
| more than 2 extensions a card | `test_the_work_is_counted_by_code` |
| a test closed out of order | `test_the_work_is_counted_by_code` |
| a round without exactly 2 cards per engineer | `test_card_rules_directly`, `test_the_work_is_counted_by_code` |
| a card without exactly 5 tests | `test_card_rules_directly`, `test_the_work_is_counted_by_code` |
| a test's category not from the ledger, or set by the engineer's note | `test_categories_and_forecast_scores_on_fixed_records`, `test_every_test_gets_a_category_from_the_ledger` |
| "holds alone" at a lower threshold | `test_categories_and_forecast_scores_on_fixed_records` |
| `cause: hypothesis` for a card that held alone | `test_reflection_causes_directly` |
| `untested` for a card whose tests ran, or a failed card without a cause | `test_reflection_causes_directly`, `test_the_reflection_must_agree_with_the_categories` |
| submissions not counted after admission | `test_the_work_is_counted_by_code` |
| the test missing from the ledger record | `test_the_work_is_counted_by_code` |
| the lead's pick becomes the final set | `test_the_team_union_is_final_and_the_lead_pick_is_kept_beside_it` |
| the lead keeps going after valid output, or past its cap | `test_the_lead_is_capped_stops_on_valid_output_and_hands_over_the_rest` |
| the lead's leftover not handed over, or not to the round it opens | `test_the_lead_is_capped_stops_on_valid_output_and_hands_over_the_rest` |
| the select share not reserved from the engineers | `test_the_lead_is_capped_stops_on_valid_output_and_hands_over_the_rest` |
| a hand-over from a phase without valid cards | `test_without_valid_cards_the_cell_fails_inside_the_cap` |
| the reading pack not copied to every L3R researcher | `test_the_reading_control_gives_every_researcher_the_pack` |
| only the default reading pack hidden from sessions | `test_the_sweep_launcher_runs_and_records_lead_team_v2` |
| v1's prompts or constants changed | `test_earlier_designs_keep_their_identities` |
| a same-test near-copy mark decides the test, other near-copies pass, or a record without a mark is treated as one | `test_a_near_copy_of_the_same_test_is_judged_by_its_own_scores`, `test_categories_and_forecast_scores_on_fixed_records` |
| closing a test is not work, so the round ends | `test_closing_a_test_keeps_the_engineers_round_going` |
| engineers not told to nominate | `test_the_engineer_prompt_asks_for_nominations` |
| `p_adds` not split into round 1 and later rounds | `test_every_test_gets_a_category_from_the_ledger` |

## The one scoring pass (`tests/test_slate.py`)

The slate (`score/slate.py`), the panels on disk (`score/panels.py`) and the pass (`score/score_slate.py`), on a small
archive of finished cells in the native store format, including a fake 64-session sealed store whose columns differ from the
development store's. Every guard was broken once by a script on a copy and the tests rerun (2026-12-02). Two breaks got
through the first time and the tests were made stronger: the sealed store now has a new stock that sorts first, and the published receipts are
tried after the output has been moved away.

| Guard removed | Caught by |
|---|---|
| a failing day not recorded, or the factor lost on every day | `test_a_failing_day_costs_that_day_only` |
| an output that changes between two runs kept on test days, or on development days dropped | `test_an_output_that_changes_is_dropped_on_test_days_and_kept_on_development_days` |
| bars after the cutoff not changed in the second run | `test_a_factor_that_reads_past_the_cutoff_is_dropped_on_test_days` |
| saved panels ignored, or a factor's code not checked against its ID | `test_panels_resume_from_disk` |
| development columns taken as the first ones of the joined store | `test_sealed_pass_on_a_fake_store_end_to_end` |
| a cell matched to no archived run, or to several; archived runs nobody claims | `test_cells_and_archived_runs_must_match_both_ways` |
| a near-copy of a dropped factor kept in `union-32`, or the sign of the correlation counted | `test_best_distinct_drops_a_factor_close_to_any_better_one` |
| the slate's grid, policy, store, model, hash, cells, sets or comparison days not checked | `test_slate_check_refuses_what_the_repository_contradicts` |
| the machine check skipped, or the sealed store opened before it | `test_the_machine_must_reproduce_the_archived_development_scores` |
| many failures at once scored as if they were the factors' | `test_many_failures_at_once_point_at_the_machine`, `test_rehearsal_gives_the_manifest_scorers_numbers` |
| labels not demeaned in the block fit; `union-all` fitted another way | `test_one_model_on_every_factor_is_the_fixed_model` |
| sealed days in the training set; the pass skips `--prepare-only` | `test_rehearsal_gives_the_manifest_scorers_numbers`, `test_the_machine_must_reproduce_the_archived_development_scores` |
| no receipt beside a manifest, or a receipt that is not read | `test_sealed_pass_on_a_fake_store_end_to_end` |
| the slate command writes over a slate, accepts a changed manifest, drops `--leave-out` or prints another hash | `test_the_slate_command_builds_the_same_slate_and_writes_its_hash` |

C3's grid (`tests/test_brute_force.py`) is checked against the raw arrays, not through the code under test. The hash of
the 200 factors is pinned.

## The unseal rules and the belief verdicts (`tests/test_unseal.py`, `tests/test_verdicts.py`)

Synthetic books with known effects, then a rehearsal of the whole pass read by the same functions. Every guard was broken
once by a script on a copy and the tests rerun (2026-12-02). The first time round 15 breaks got through and the tests were
made stronger; in the last round all were caught, and untouched copies passed the same tests, so a "caught" is the break and
not the copying. The leans came later the same night with 48 breaks of their own: three got through the first time.

| Guard removed | Caught by |
|---|---|
| a signal without one standard error, without two of three parts, or contradicted by the t instead of the sign of the mean | `test_a_signal_needs_one_standard_error_and_two_of_three_parts` |
| a paired rule without a majority of pairs, the t or the rank IC; the difference or the two team sizes swapped | `test_paired_rules_need_a_majority_in_the_same_direction_and_the_rank_ic` |
| two pairs judged; design pairs of any team size; L5 compared with L3R instead of L3 | `test_design_rules_pair_the_named_cells_only` |
| E1r or the anchors counted as a condition of their own | `test_conditions_join_the_sweeps_of_one_design_and_weigh_the_same` |
| the agents' or the baseline's book not scaled, or scaled by the window's own volatility | `test_beating_the_baseline_compares_scaled_books` |
| beating the baseline without most of the conditions | `test_beating_the_baseline_takes_most_of_the_conditions` |
| no bar on the rank correlation of the designs | `test_ranking_compares_the_order_of_the_designs` |
| two layers that contradict each other not flagged; harm not harm enough; the layers swapped; harm on one layer read as useful; a lean that speaks before a label; layers that lean apart read as a lean | `test_conclusions_read_both_layers` |
| the retention label one step up; the cost bar at zero | `test_numbers_that_decide_nothing` |
| the luck of one cell counted as signal of its condition | `test_luck_inside_a_condition_is_not_signal` |
| simulated windows that keep the means, ignore the volatility, shrink the references too, or draw single days | `test_odds_say_what_the_rules_do_on_windows_with_and_without_signal` |
| belief odds without the cells' own errors, the shared shift or the benefit, or at the development threshold | `test_belief_odds_include_each_cells_own_error_and_the_shared_shift` |
| a belief called useless on a window without signal | `test_no_belief_is_called_useless_on_a_window_without_signal`, `test_no_benefit_needs_a_window_in_which_something_was_earned` |
| E1's cells without a second selection rule; cells in another order than the scores | `test_records_use_the_second_selection_rule_where_there_is_one` |
| a missing set not replaced; the second rule judged on the first sets; the window read twice; the days' error left out | `test_the_registered_conclusions_come_from_both_layers_and_the_same_records` |
| scores of another slate accepted | `test_the_scoring_pass_feeds_the_rules_end_to_end` |
| cells cross-validated on different days | `test_the_development_book_needs_the_same_days_for_every_cell` |
| survival that ignores the development direction, or counts a factor that has none | `test_survival_counts_a_factor_in_its_development_direction` |
| the ceiling's share of another row than the oracle; the best condition chosen on the window | `test_the_ceiling_table_and_the_round_curve` |
| the development threshold on held-out days | `test_held_out_days_have_their_own_threshold` |
| one selection rule enough; harm and no benefit read as unclear | `test_the_two_selection_rules_must_agree` |
| a tiny gain read as `helps`; the shared shift left out of the bound | `test_labels_on_fixed_numbers` |
| blocks of days ignored; the independent-day error not the floor | `test_daily_noise_widens_the_bound_and_blocks_keep_runs_of_days_together` |
| several controls for one cell accepted | `test_cells_are_paired_on_the_named_keys_only` |
| two cells with the mechanism share one control | `test_two_cells_with_the_mechanism_never_share_one_control` |
| the 7.2M arm or E2's own directions arm without a family | `test_experiment_names_map_to_families` |
| the pairs' own scatter ignored, or added to the day error instead of taking the larger | `test_a_bound_is_never_tighter_than_the_pairs_scatter` |
| the quantile not widened for a shift that rests on one rerun | `test_the_quantile_knows_how_little_the_shift_rests_on` |
| a lean without one error, without two thirds of the pairs (or lost to rounding), against the other selection rule, beside a label or from one pair; up and down swapped | `test_a_lean_needs_one_error_two_thirds_of_the_pairs_and_the_other_rules_side` |
| a bar at which a plain rerun of one design leans | `test_the_checks_pass_on_the_archived_numbers` |
| leans on a window without signal | `test_a_window_without_signal_has_no_leans`, `test_leans_on_both_layers_reach_the_conclusions_and_the_page` |
| the rule's version and its bars missing from the output | `test_the_settings_say_which_rule_was_used` |
| a check that does not say whether it passes | `test_a_check_that_reads_the_wrong_label_says_so` |
| the second rule of E1 and E2r missing on development records | `test_development_records_hold_both_selection_rules` |
| `--plan` that ignores the shift, the scatter, the benefit, the second selection rule or its own options, or miscounts the leans | `test_what_an_arm_could_conclude_before_it_is_run` |
| belief odds that miss the leans, judge the development layer by the window's days or threshold, or print the wrong columns | `test_belief_odds_count_the_leans_and_what_both_layers_say`, `test_the_belief_odds_table_shows_labels_then_leans_then_both_layers` |
| the final conclusion or the printed page without a layer's lean, or with the other layer's | `test_leans_on_both_layers_reach_the_conclusions_and_the_page` |
