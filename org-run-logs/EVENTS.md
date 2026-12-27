# The events of the logs, and what was taken out

28 runs, 108,896 events, 98 kinds. Every event keeps its place, its `seq` (the number of its line), its
`time` (UTC) and its `type`.

## The form of a value that was taken out

| Form | Used for | Written as |
|---|---|---|
| text | a factor's name, hypothesis or description, a ledger entry, a board post, a note, an error text, a file path | `{"redacted": true, "chars": N}`: N characters |
| value | a score, a label from a short list, a process number, an amount in dollars | `{"redacted": true}` |
| marker | a text, or a part of one, where a program requires a text | `[redacted N chars]` |

A `null` in the original stays `null`.

## Every kind of event

`a.{b, c}` stands for `a.b` and `a.c`, `[]` for the members of a list, and `<id>` for a key that is the ID of a
seat, a factor or a job. In the last column `(text)` and `(value)` say in which form the field was taken out. The
`text` of `swarm_message` and of `charter_check` is kept in the five charter runs in the cut-down form the README
describes, and is a marker in the four Swarm runs.

| Event | Events | Runs | Kept | Taken out |
|---|---:|---:|---|---|
| `adaptive_grant` | 404 | 22 | `response_reserve, round, balances.<id>, draw_room.<id>, hard.<id>, targets.<id>` | – |
| `adaptive_release` | 45 | 13 | `before_work, round, credits.<id>, pending.{cio, committee1, committee2, committee3, division_lead1, division_lead2, function_lead1, function_lead2, pi}, returned.{cio, committee1, committee2, committee3, division_lead1, division_lead2, function_lead1, function_lead2, pi}` | – |
| `adaptive_settle` | 403 | 21 | `remaining, round, charged.<id>, returned.<id>` | – |
| `adaptive_stop` | 144 | 9 | `agent, completed, reason, remaining, round, stage, stalled` | – |
| `agent_done` | 239 | 25 | `agent, charged_tokens, round_charged_tokens[], sessions, status, token_budget, total_tokens` | – |
| `allocation` | 2 | 2 | `agent, max_move, moved, phase, round, moves.<id>` | – |
| `baseline_scored` | 28 | 28 | – | `cv_ic (value), cv_pnl_bps (value), cv_se_bps (value), factors (text)` |
| `charter_check` | 105 | 2 | `agent, allowance, approved_by[], broadcast, builds_on[], factor_id, failed[], kind, passed, phase, round, spent, text, to, verdicts[][], moves.<id>` | – |
| `committee_incomplete` | 1 | 1 | `agent, missing[], round` | – |
| `context_allocation` | 15 | 2 | `floor, round, pressure.{code, idea, test, validation}, weights.{code, idea, test, validation}` | – |
| `context_dispatch` | 159 | 2 | `agent, brief_chars, phase, prompt_chars, role, round, session` | – |
| `context_read` | 1,247 | 2 | `agent, chars, key, phase, round, session, source` | – |
| `directions` | 50 | 12 | `agent, binds, phase, round` | `given.<id> (text)` |
| `directions_assigned` | 28 | 28 | `division, seed, directions.<id>` | – |
| `evaluate` | 5,014 | 27 | `agent, attempts, factor_ids[], folds, job, phase, round, folds[].{train_end, valid_end, valid_start}` | – |
| `factor_refused` | 1 | 1 | `agent, factor_id, round` | – |
| `final_set` | 23 | 23 | `factor_ids[]` | – |
| `gate_queue` | 32 | 10 | `beyond_cap[], factor_ids[], round, sent_past_the_gate[], judges.<id>[]` | – |
| `gate_result` | 30 | 9 | `approved[], never_reviewed[], rejected[], round, sent_past_the_gate[], results.<id>.{approvals, rejections, result, reviewed}` | – |
| `gate_vote` | 50 | 9 | `agent, phase, round, votes.<id>` | `reasons.<id> (text)` |
| `guard_hit` | 864 | 26 | `agent, bytes, denied_tool_calls, external_tools, foreground_calls, foreground_timeouts, kind, limit, phase, process_bytes, round, sandbox_refusals, tree_bytes` | `pid (value)` |
| `handover` | 227 | 5 | `agent, items[], kind, phase, round, feedback_refs.{i2-r01-1[], i2-r01-2[], i2-r01-3[], i2-r01-4[], i2-r01-5[], i2-r02-1[], i2-r02-2[], i2-r02-3[], i2-r02-4[], i2-r02-5[], i2-r02-6[], i2-r02-7[], i2-r02-8[], i2-r02-9[], i3-r01-1[], i3-r02-1[], i3-r02-2[], i4-r02-1[], i5-r01-1[], i5-r02-1[], i7-r02-1[]}, results.<id>` | `idea_families.{i1-r01-1 (value), i1-r01-10 (value), i1-r01-11 (value), i1-r01-12 (value), i1-r01-13 (value), i1-r01-14 (value), i1-r01-15 (value), i1-r01-16 (value), i1-r01-17 (value), i1-r01-18 (value), i1-r01-19 (value), i1-r01-2 (value), i1-r01-20 (value), i1-r01-21 (value), i1-r01-22 (value), i1-r01-23 (value), i1-r01-24 (value), i1-r01-25 (value), i1-r01-26 (value), i1-r01-27 (value), i1-r01-28 (value), i1-r01-29 (value), i1-r01-3 (value), i1-r01-30 (value), i1-r01-31 (value), i1-r01-32 (value), i1-r01-33 (value), i1-r01-34 (value), i1-r01-35 (value), i1-r01-36 (value), i1-r01-37 (value), i1-r01-38 (value), i1-r01-39 (value), i1-r01-4 (value), i1-r01-40 (value), i1-r01-5 (value), i1-r01-6 (value), i1-r01-7 (value), i1-r01-8 (value), i1-r01-9 (value), i1-r02-1 (value), i1-r02-10 (value), i1-r02-11 (value), i1-r02-12 (value), i1-r02-13 (value), i1-r02-14 (value), i1-r02-15 (value), i1-r02-16 (value), i1-r02-17 (value), i1-r02-18 (value), i1-r02-19 (value), i1-r02-2 (value), i1-r02-20 (value), i1-r02-21 (value), i1-r02-22 (value), i1-r02-23 (value), i1-r02-24 (value), i1-r02-25 (value), i1-r02-26 (value), i1-r02-27 (value), i1-r02-28 (value), i1-r02-29 (value), i1-r02-3 (value), i1-r02-30 (value), i1-r02-31 (value), i1-r02-32 (value), i1-r02-33 (value), i1-r02-34 (value), i1-r02-35 (value), i1-r02-36 (value), i1-r02-4 (value), i1-r02-5 (value), i1-r02-6 (value), i1-r02-7 (value), i1-r02-8 (value), i1-r02-9 (value), i2-r01-1 (value), i2-r01-2 (value), i2-r01-3 (value), i2-r01-4 (value), i2-r01-5 (value), i2-r02-1 (value), i2-r02-2 (value), i2-r02-3 (value), i2-r02-4 (value), i2-r02-5 (value), i2-r02-6 (value), i2-r02-7 (value), i2-r02-8 (value), i2-r02-9 (value), i3-r01-1 (value), i3-r02-1 (value), i3-r02-2 (value), i4-r01-1 (value), i4-r01-2 (value), i4-r02-1 (value), i4-r02-2 (value), i5-r01-1 (value), i5-r01-2 (value), i5-r01-3 (value), i5-r01-4 (value), i5-r02-1 (value), i6-r01-1 (value), i6-r02-1 (value), i7-r02-1 (value), i8-r01-1 (value), i8-r02-1 (value)}` |
| `host_pause` | 7 | 5 | `available, reason, swap_bytes` | – |
| `host_resume` | 7 | 5 | `available, pause_seconds, paused_for` | – |
| `job_failed` | 47 | 18 | `action, agent, job, phase, round` | `error (text)` |
| `job_finished` | 11,585 | 27 | `action, agent, job, phase, round, seconds` | – |
| `job_queued` | 11,632 | 27 | `action, agent, job, outstanding[], phase, round` | – |
| `job_started` | 11,632 | 27 | `action, agent, job, phase, queue_seconds, round` | – |
| `lab_brief` | 95 | 3 | `agent, feedback_round, feedback_stage, folds, has_talk, round, speaker, stage` | – |
| `lab_message` | 94 | 3 | `agent, phase, proof, round, session, payload.{ref, round, speaker, stage}, payload.feedback.<id>.assessment, proof.{action, job}, proof.metrics.days` | `payload.{avoid (text), evidence (text), hypothesis (text), limits (text), method (text), next (text), reason (text), response (text)}, payload.feedback.<id>.{comment (text), direction (text)}, proof.metrics.{ic (value), marginal_bps (value), pnl_bps (value), se_bps (value)}` |
| `lab_report_due` | 18 | 3 | `agent, phase, remaining, round, stage` | – |
| `lab_window` | 10 | 3 | `round, stage, caps.<id>, round_caps.<id>, work.<id>` | – |
| `launch_held` | 3 | 3 | `agent, reason` | – |
| `ledger_records` | 59 | 26 | `round, records[].{agent, builds_on[], ic, id, marginal_bps, marginal_se_bps, round, same_round_duplicate_of, status, verdict}, records[].nearest.kind` | `records[].{family (value), hypothesis (text), ic (value), marginal_bps (value), marginal_se_bps (value), max_abs_corr_seen (value), name (text), pnl_bps (value), reason (text), se_bps (value)}, records[].nearest.{corr (value), name (text)}` |
| `nominate` | 915 | 22 | `agent, factor_ids[], phase, replaced, replaced[], round` | – |
| `org_action` | 11,849 | 28 | `action, agent, factor_id, outcome, phase, role, round, rule, target.{channel, count, directive, gate, item, kind, line, line_count, line_weight, op, phase, pipeline, record, scope, via}` | – |
| `org_phase` | 84 | 17 | `agent, can_renew, charged, covered, decision, expected, hard_limit, output, pending_seats[], phase, round, sessions, target, stage_hard.{prepare, vote}` | – |
| `org_round_budgets` | 2 | 2 | `round, allocation.<id>, base.<id>, draw_room.<id>, moves.<id>` | – |
| `org_seats` | 28 | 28 | `accounting, binding, team_tokens, template, budgets.{<id>, cio, committee1, committee2, committee3, division_lead1, division_lead2, function_lead1, function_lead2, lead1, pi}` | – |
| `org_step` | 93 | 6 | `beyond_cap[], round, stage, inbox.<id>[], returned.<id>[]` | – |
| `org_step_closed` | 93 | 6 | `round, scored[], stage` | – |
| `post` | 648 | 22 | `agent, kind, round, text` | `text (text)` |
| `queue_backpressure` | 9 | 4 | `agent, available, blocked, paused, phase, round` | – |
| `quick` | 4,094 | 27 | `agent, days, factor_id, job, phase, round` | – |
| `quick_item` | 296 | 3 | `agent, factor_id, item, job, phase, round` | – |
| `read` | 1,538 | 28 | `agent, factor_ids[], phase, records, round, view` | – |
| `rejected` | 653 | 28 | `action, agent, phase, reason, round` | – |
| `reports_compiled` | 8 | 1 | `authors[], lead, missing[], round` | – |
| `research_decision` | 69 | 10 | `agent, decision, evidence, phase, reminder_request, request, round, session` | – |
| `research_reminder` | 237 | 12 | `agent, charged, charged_since_delivery, idle, phase, progress, request, round, session, target` | – |
| `research_report` | 84 | 1 | `agent, phase, proof, revision, round, session, payload.{decision, ref, round}, proof.{action, job}, proof.metrics.days` | `payload.{ask (text), finding (text), headline (text), next (text)}, proof.metrics.{ic (value), marginal_bps (value), marginal_se_bps (value), pnl_bps (value), rank_ic (value), rank_ic_se (value), se_bps (value)}` |
| `research_report_due` | 15 | 1 | `agent, phase, remaining, round, session, when` | – |
| `research_suggestions` | 144 | 2 | `agent, round, suggested[]` | – |
| `research_window` | 722 | 21 | `agent, checks, idle, phase, progress, requests, round, session` | – |
| `rolling_close` | 5 | 5 | `reason, remaining, rounds` | – |
| `rolling_extend` | 13 | 4 | `minimum, new_scored, remaining, round` | – |
| `rolling_grant` | 109 | 5 | `remaining, response_reserve, round, stage, grants.{<id>, lead1}, inbox.<id>, pressure.{code, idea, test, validation}, work_targets.{<id>, lead1}` | – |
| `rolling_settle` | 109 | 5 | `remaining, round, stage, charged.{<id>, lead1}, returned.{<id>, lead1}` | – |
| `rolling_stop` | 141 | 5 | `agent, completed, reason, remaining, round, stage, stalled` | – |
| `round_budgets` | 64 | 27 | `round, charged.<id>, targets.<id>` | – |
| `round_closed` | 65 | 27 | `attempts, distinct_factors, evaluate_calls, factors[], posts[], quick_checks, round, submissions, factors[].{agent, builds_on[], directive, ic, id, item, round}, factors[].submissions[].{agent, builds_on[], directive, id, item, round}, posts[].{agent, channel, kind, round}` | `factors[].{family (value), hypothesis (text), ic (value), max_abs_corr (value), name (text), pnl_bps (value), se_bps (value), why (text)}, factors[].submissions[].{family (value), hypothesis (text), name (text), why (text)}, posts[].text (text)` |
| `round_opened` | 66 | 28 | `attempts, distinct_factors, evaluate_calls, quick_checks, round, submissions` | – |
| `scope_base` | 244 | 11 | `cv_pnl_bps, cv_se_bps, factor_ids[], round, scope` | `cv_pnl_bps (value), cv_se_bps (value)` |
| `select` | 23 | 23 | `factor_ids[], source` | – |
| `selection_built` | 23 | 23 | `final_set[], nominated[], rule, nomination_greedy.factor_ids[], team_pool.{accepted, cap, cap_binding, distinct_cut_by_cap, factor_ids[], max_corr, near_copies_skipped, nominated, nominated_cut_by_cap, pool}, without_gate.factor_ids[]` | `nomination_greedy.cv_pnl_bps (value), without_gate.cv_pnl_bps (value)` |
| `session_ended` | 923 | 27 | `agent, estimated_cost, phase, rate_limits[], round, session, status, guard.{denied_tool_calls, external_tools, foreground_calls, foreground_timeouts, sandbox_refusals}, tokens.{cache_creation_input_tokens, cached_input_tokens, charged_tokens, input_tokens, output_tokens, reasoning_output_tokens, requests, total_tokens, uncached_input_tokens}` | `cost_usd (value), transcript (text), rate_limits[].{rateLimitType (value), resetsAt (value), status (value)}, rate_limits[].utilization.seven_day (value)` |
| `session_started` | 926 | 28 | `agent, budget_usd, phase, round, session, token_budget` | – |
| `stage_weights` | 15 | 2 | `agent, round, weights.{code, idea, test, validation}` | – |
| `stats_called` | 1,352 | 14 | `agent, names[], phase, request, round, session` | – |
| `submission_scored` | 2,507 | 26 | `agent, factor_id, job, round, status, score.{days, ic, most_similar[]}, score.most_similar[].{id, kind}` | `name (text), reason (text), score.{breakeven_cost_bps_per_side (value), ic (value), large_pnl_bps (value), max_abs_corr_seen (value), pnl_bps (value), rank_ic (value), se_bps (value), sharpe (value), small_pnl_bps (value), t_stat (value)}, score.marginal.{marginal_bps (value), marginal_se_bps (value), t (value), team_best_set_cv_pnl_bps (value), with_this_factor_cv_pnl_bps (value)}, score.most_similar[].{corr (value), name (text)}` |
| `submit` | 2,524 | 27 | `agent, factor_id, job, phase, round` | `name (text), why (text)` |
| `swarm_close` | 8 | 8 | `charged, remaining, round, residual_attribution.<id>` | – |
| `swarm_failed` | 1 | 1 | `agent, error, grant_id, round` | – |
| `swarm_grant` | 380 | 9 | `agent, grant_id, hard, reserve, round, target, unreserved` | – |
| `swarm_message` | 785 | 9 | `agent, broadcast, message_id, recipients[], round, text` | – |
| `swarm_read` | 674 | 9 | `agent, message_ids[], round` | – |
| `swarm_recall` | 6 | 1 | `agent, cycle, evaluate, grant_id, idle_cycles, quick, reserve, resting[], round, settled, submit, target, team_cap, team_remaining, window_remaining` | – |
| `swarm_rest` | 370 | 9 | `agent, round` | – |
| `swarm_settle` | 380 | 9 | `agent, charged, grant_id, returned, round, unreserved` | – |
| `swarm_spawn` | 74 | 9 | `agent, child, invitation, round` | – |
| `swarm_start` | 9 | 9 | `agent, capacity, round, team_cap` | – |
| `swarm_stop` | 5 | 4 | `agent, reason, round` | – |
| `swarm_wake` | 208 | 9 | `agent, round` | – |
| `swarm_window` | 18 | 9 | `limit, opening, quantum, round` | – |
| `team_base` | 57 | 23 | `cv_pnl_bps, cv_se_bps, factor_ids[], round` | `cv_pnl_bps (value), cv_se_bps (value)` |
| `token_usage` | 29,805 | 28 | `agent, phase, round, tokens.{cache_creation_input_tokens, cached_input_tokens, charged_tokens, input_tokens, output_tokens, reasoning_output_tokens, requests, total_tokens, uncached_input_tokens}` | – |
| `tool_budget` | 21 | 4 | `agent, maximum, round, target` | – |
| `toolbox` | 25 | 4 | `agent, feedback, name, op, phase, role, round, sha256` | – |
| `transcript_audit` | 923 | 27 | `agent, flagged[], phase, round, scratch_analyses, flagged[].kind` | `flagged[].path (text)` |
| `trial_failed` | 4 | 4 | `error` | – |
| `trial_finished` | 23 | 23 | `attempts, distinct_factors, evaluate_calls, quick_checks, submissions` | `spent_usd (value)` |
| `trial_started` | 28 | 28 | the content of `trial.json` | – |
| `v4_continuation` | 13 | 1 | `agent, decision, remaining, renewed, round, session` | – |
| `v4_path_saved` | 14 | 1 | `agent, decision, digest, phase, round, session` | – |
| `v4_reconsideration` | 23 | 1 | `agent, factor_id, job, phase, round, source_session, vote` | – |
| `v4_review_queue` | 7 | 1 | `deferred[], excluded[], missing[], passed[], reconsider[], round` | – |
| `v4_test_evidence` | 17 | 1 | `agent, phase, round, results.<id>.{hypothesis, integrity, marginal, result, source_session, statistics}` | `results.<id>.note (text)` |
| `watchdog_started` | 28 | 28 | `agent_hard, agent_soft, interval, kill_below, max_pause, memory_metric, pause_below, resume_above, resume_after, swap_growth, swap_window, workdir_hard, workdir_interval, workdir_warn` | – |
