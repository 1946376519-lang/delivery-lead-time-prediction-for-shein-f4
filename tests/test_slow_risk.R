library(data.table)
source("R/slow_risk.R")

expect_error <- function(expr) {
  stopifnot(inherits(tryCatch(force(expr), error = identity), "error"))
}
near <- function(x, y) isTRUE(all.equal(x, y, tolerance = 1e-12))

# Empirical rank, strict boundaries, and tied predictions (including all equal).
stopifnot(identical(slow_risk_quantile(c(40, 20, 10, 30), c(25, 50, 90)), c(10, 20, 40)))
stopifnot(identical(slow_risk_bins(c(9, 1:8, 9, 10)), c(8L, 1L, 1:7, 8L, 10L)))
stopifnot(all(slow_risk_bins(rep(12, 30)) == 1L))
stopifnot(slow_risk_bins(1:20)[18L] == 9L, slow_risk_bins(1:20)[19L] == 10L)

# Overall ranking differs from within-carrier ranking. Empty deciles stay visible.
pkg <- data.table(pkg_no = as.character(1:20),
                  lgs_company_nm = rep(c("A", "B"), each = 10L))
a <- slow_risk_assign(pkg, 1:20)
b <- slow_risk_assign(pkg, c(rep(1L, 10L), rep(2L, 10L)))
stopifnot(identical(which(a$overall == 10L), c(19L, 20L)),
          identical(which(a$carrier == 10L), c(10L, 20L)),
          all(b$overall[1:10] == 1L), all(b$overall[11:20] == 6L), all(b$carrier == 1L))
truth <- pkg[, .(pkg_no, lgs_company_nm,
                 pay_time = as.POSIXct("2026-08-25", tz = "UTC") + rep(0:2 * 86400, length.out = 20),
                 y_total_hours = c(239, 240, 241, 335, 336, 337, 479, 480, 481, rep(100, 11)))]
truth[, issue_time := pay_time + 7200]
s <- slow_risk_summarize(truth, 1:20, a)
stopifnot(nrow(s$deciles) == 30L, nrow(s$high_rest) == 6L, nrow(s$comparisons) == 3L,
          sum(s$deciles[scope == "overall", gt240_n]) == 7L,
          sum(s$deciles[scope == "overall", gt336_n]) == 4L,
          sum(s$deciles[scope == "overall", gt480_n]) == 1L,
          s$comparisons[scope == "overall", status] == "insufficient_evidence",
          s$high_rest[scope == "overall" & group == "high", pre_issue_mean] == 2)
zero <- slow_risk_summarize(truth, c(rep(1L, 10L), rep(2L, 10L)), b)
stopifnot(zero$deciles[scope == "overall" & decile == 10, n] == 0L,
          zero$deciles[scope == "overall" & decile == 10, gt336_n] == 0L,
          is.na(zero$deciles[scope == "overall" & decile == 10, gt336_rate]),
          zero$comparisons[scope == "overall", ratio_status] == "empty_group",
          is.na(zero$comparisons[scope == "overall", pp_diff]))
expect_error(slow_risk_summarize(truth[20:1], 1:20, a))

# Rate ratio zero policy, both eligibility gates and exact effect boundaries.
compare <- function(high_n = 1000, rest_n = 1000, high_days = 3, rest_days = 3,
                    high_events = 30, rest_events = 20, scope = "overall") {
  slow_risk_compare(data.table(scope = scope, carrier = if (scope == "overall") "ALL" else "TEST",
    group = c("high", "rest"),
    n = c(high_n, rest_n), pay_days = c(high_days, rest_days),
    gt336_n = c(high_events, rest_events)))
}
stopifnot(compare()$supported, near(compare()$pp_diff, 1), near(compare()$rate_ratio, 1.5),
          near(compare()$high_capture_rate, 0.6))
stopifnot(!compare(high_events = 36, rest_events = 25)$supported,
          !compare(high_events = 15, rest_events = 10)$eligible,
          !compare(high_n = 999)$eligible,
          !compare(rest_days = 2)$eligible,
          compare(high_n = 200, rest_n = 200, scope = "carrier")$supported,
          !compare(high_n = 199, scope = "carrier")$eligible,
          compare(high_events = 30, rest_events = 0)$supported,
          is.infinite(compare(high_events = 30, rest_events = 0)$rate_ratio),
          is.na(compare(high_events = 0, rest_events = 0)$rate_ratio),
          is.na(compare(high_events = 0, rest_events = 0)$high_capture_rate),
          compare(high_events = 0, rest_events = 0)$ratio_status == "both_zero",
          compare(high_events = 0, rest_events = 40)$pp_diff == -4)
stopifnot(compare(high_events = 18, rest_events = 12)$eligible,
          !compare(high_events = 17, rest_events = 12)$eligible)

# P98.5 extra gate compares high rates directly, not the high-minus-rest gaps.
p90 <- compare(high_events = 20, rest_events = 20)
p985 <- compare(high_events = 30, rest_events = 40)
pair <- slow_risk_candidates(p90, p985, a, a)
stopifnot(pair$extra_supported, near(pair$high_rate_diff_pp, 1), pair$high_overlap_n == 2L)
p90[, eligible := FALSE]
stopifnot(!slow_risk_candidates(p90, p985, a, a)$extra_supported)

# Three seeds per date, two supporting seeds per date and all three dates.
folds <- c("dev1", "dev2", "holdout")
seeds <- 20261117:20261119
date_rows <- CJ(fold = folds, seed = seeds)
date_rows[, `:=`(carrier = "ALL", scope = "overall", method = "P985",
                  eligible = TRUE, supported = seed != 20261119L, n_validation = 2000L)]
candidate_rows <- copy(date_rows)[, `:=`(both_eligible = eligible, extra_supported = supported)]
extra <- slow_risk_verdict(date_rows, candidate_rows, folds, seeds)
stopifnot(nrow(extra) == 6L, all(extra$date_pass), all(extra$repeated_pass))
date_rows[fold == "dev2" & seed == 20261118L, supported := FALSE]
candidate_rows <- candidate_rows[!(fold == "holdout" & seed == 20261119L)]
v <- slow_risk_verdict(date_rows, candidate_rows, folds, seeds)
stopifnot(!any(v$repeated_pass),
          !v[criterion == "P985_support" & fold == "dev2", date_pass],
          !v[criterion == "P985_extra_vs_P90" & fold == "holdout", date_pass])

# Saved RDS positions and IDs must match the fit and source in original order.
ids <- c("a", "b", "c", "d", "e")
fit <- c(1L, 3L, 4L)
saved <- list(pkg_no = c("d", "a"), original_row = c(4L, 1L), fit_position = c(3L, 1L))
stopifnot(identical(slow_risk_verify_sample(saved, fit, ids, 2L), c(4L, 1L)))
expect_error(slow_risk_verify_sample(saved, fit, ids, 3L))
expect_error(slow_risk_verify_sample(within(saved, pkg_no <- rev(pkg_no)), fit, ids, 2L))
expect_error(slow_risk_verify_sample(within(saved, fit_position <- rev(fit_position)), fit, ids, 2L))
expect_error(slow_risk_verify_sample(list(pkg_no = c("a", "a"), original_row = c(1L, 1L),
                                         fit_position = c(1L, 1L)), fit, ids, 2L))
expect_error(slow_risk_verify_sample(list(pkg_no = c("b", "a"), original_row = c(2L, 1L),
                                         fit_position = c(2L, 1L)), fit, ids, 2L))

# At the UTC cutoff a label is not visible. Validation includes the start instant
# and stops just before the exclusive end.
cutoff <- as.POSIXct("2026-08-11", tz = "UTC")
start <- as.POSIXct("2026-08-25", tz = "UTC")
end <- as.POSIXct("2026-09-03", tz = "UTC")
time_fixture <- data.table(pay_time = c(cutoff - 20, cutoff - 20, cutoff,
                                       start - 1, start, end - 1, end),
                           issue_time = c(cutoff - 10, cutoff, cutoff,
                                          start, start, end, end),
                           sign_time = c(cutoff - 1, cutoff, cutoff + 1,
                                         start + 1, start + 1, end + 1, end + 1))
split <- slow_risk_split(time_fixture, cutoff, start, end)
stopifnot(identical(split$history, 1:2), identical(split$fit, 1L),
          identical(split$validation, 5:6))
cat("Slow-risk protocol tests passed\n")
