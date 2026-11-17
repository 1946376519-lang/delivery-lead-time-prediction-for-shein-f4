# F4 project research instructions

The user adopted `docs/research-principles.md` version 1.0 on 2026-11-17 and requires subsequent work to follow it. Read that document before designing, changing, or interpreting experiments. On GitHub the same document is at the repository root, `research-principles.md`.

- Write the research question, competing explanation, comparison, time windows and evidence limits before running a new experiment. Routine work within an already authorized protocol does not require repeated approval.
- Keep original data unchanged. Do not discard valid long-transit packages as outliers. Record justified cleaning rules, counts, and affected groups. Investigate ambiguous records rather than silently deleting them.
- Separate descriptive full-label diagnostics from information available to fitting and method selection at the simulated cutoff. Report carrier-level label maturity and missing slow-tail limitations.
- Start with overall and time summaries, then carriers and supported route/geography groups. Report counts and counterexamples; avoid conclusions from sparse combinations or one window.
- Compare methods on the same evaluation packages. Disclose training sample, history length, recency and maturity differences. New random seeds or overlapping windows do not provide independent future data.
- Fit routing rules and fusion weights from earlier available evidence. Evaluate the final package predictions with the complete official A formula. A is lower-is-better and cannot be averaged across methods or independently minimized by adding provider absolute errors.
- Keep previously viewed validation windows labeled as reused evaluation. Do not describe them as a fresh holdout.
- Preserve reproducibility through code/configuration hashes or commits, seeds, versions, split counts and complete major results, including failures.
- Report findings using “发现—证据—边界—行动”. Distinguish descriptive association, predictive evidence and causal claims.
- Apply `docs/hypothesis-review.md` (GitHub root: `hypothesis-review.md`). Lead with the hypothesis verdict, per-window evidence/counterexamples and the keep/stop/pivot decision. Seed-mean scores belong in supplementary material. Stop expanding an unsupported implementation; distinguish sample bias or an untested condition from disproving a broader business hypothesis. Do not rewrite locked protocols after seeing results.
- GitHub contains the team's process documentation and aggregate experiment records. Keep competition source data, package-level outputs, provider-specific derived records, model artifacts and secrets in the controlled local environment.

For round two, the authorized protocol is `docs/repeat-protocol.md` locally and `repeat-protocol.md` on GitHub. Preserve the first-round result directory and candidate submission.

For round three, follow `docs/maturity-protocol.md` (GitHub root: `maturity-protocol.md`). Freeze source and target predictions. Vary only source-label availability within each comparison. Complete-source truth and cutoffs later than a target start are diagnostic only. Judge recovery of past rankings separately from improvement on later packages, using the predeclared finite-cutoff and per-pair gates.

Round-three findings are in `docs/maturity-report.md` (GitHub root: `maturity-report.md`): H1 passed the predeclared screen; H2 did not. Do not keep extending waiting times or weight searches for this fixed-candidate selector. Preserve label-availability checks and investigate temporal/order-mix explanations under a new fixed comparison. These explanations are not yet established causes; round three did not retrain or recalibrate models as labels arrived.

For round four, follow `docs/controlled-protocol.md` (GitHub root: `controlled-protocol.md`), approved 2026-11-18. Compare explicit identical training IDs, describe complete historical cohorts under shared grouping conditions, and separate changes in group proportions from changes in group means. The conditional new-feature experiment is specified there. Do not treat descriptive full-label results as information available for earlier predictions.

User-facing language: name the actual method consistently, e.g. LightGBM＋组合特征＋按物流商校准 or 按物流商计算 max(P90, P97−24小时). The user explicitly rejected invented shorthand such as 模型法/历史法 and unexplained 窗口. Use concrete payment dates, sample counts, what was fixed/changed, the observed result, and its supported conclusion. Do not bury these in a large technical appendix or replace them with average A scores.
