slow_risk_quantile <- function(x, percent) {
  if (!length(x)) return(rep(NA_real_, length(percent)))
  # Integer percentages (including 98.5%) avoid rounded-up integer ranks.
  ranks <- ceiling(length(x) * percent / 100)
  sort(x, method = "radix")[ranks]
}

slow_risk_bins <- function(pred) {
  if (!is.numeric(pred) || !length(pred) || any(!is.finite(pred))) {
    stop("Grouping requires a nonempty finite numeric prediction vector")
  }
  boundaries <- slow_risk_quantile(pred, seq.int(10, 90, by = 10))
  bins <- rep.int(1L, length(pred))
  for (boundary in boundaries) bins <- bins + (pred > boundary)
  bins
}

slow_risk_assign <- function(packages, pred) {
  ids <- packages[["pkg_no"]]
  carriers <- packages[["lgs_company_nm"]]
  if (length(pred) != length(ids) || length(carriers) != length(ids) ||
      anyNA(ids) || anyDuplicated(ids) || anyNA(carriers) || any(!nzchar(carriers))) {
    stop("Grouping requires unique IDs and an aligned prediction and carrier for every package")
  }
  assigned <- data.table(pkg_no = ids, lgs_company_nm = carriers, predicted = pred)
  assigned[, overall := slow_risk_bins(predicted)]
  assigned[, carrier := slow_risk_bins(predicted), by = lgs_company_nm]
  assigned
}

slow_risk_group_stats <- function(predicted, y, day, pre_issue) {
  n <- length(y)
  q <- slow_risk_quantile(y, c(50, 90, 97, 98.5))
  gt240 <- sum(y > 240)
  gt336 <- sum(y > 336)
  gt480 <- sum(y > 480)
  list(n = n, pay_days = uniqueN(day), pred_mean = mean(predicted),
       pred_min = min(predicted), pred_max = max(predicted), actual_mean = mean(y),
       actual_p50 = q[1L], actual_p90 = q[2L], actual_p97 = q[3L], actual_p985 = q[4L],
       gt240_n = gt240, gt240_rate = gt240 / n,
       gt336_n = gt336, gt336_rate = gt336 / n,
       gt480_n = gt480, gt480_rate = gt480 / n,
       coverage = mean(y <= predicted), pre_issue_mean = mean(pre_issue),
       remaining_mean = mean(y - pre_issue))
}

slow_risk_complete_groups <- function(stats, grid, keys) {
  result <- merge(grid, stats, by = keys, all.x = TRUE)
  counts <- intersect(c("n", "pay_days", "gt240_n", "gt336_n", "gt480_n"), names(stats))
  result[is.na(n), (counts) := 0L]
  result
}

slow_risk_compare <- function(high_rest) {
  wide <- dcast(high_rest, scope + carrier ~ group,
                value.var = c("n", "pay_days", "gt336_n"))
  setnames(wide,
           c("n_high", "n_rest", "pay_days_high", "pay_days_rest", "gt336_n_high", "gt336_n_rest"),
           c("high_n", "rest_n", "high_days", "rest_days", "high_slow_n", "rest_slow_n"))
  wide[, total_slow_n := high_slow_n + rest_slow_n]
  wide[, `:=`(
    high_share = high_n / (high_n + rest_n),
    high_slow_rate = fifelse(high_n > 0L, high_slow_n / high_n, NA_real_),
    rest_slow_rate = fifelse(rest_n > 0L, rest_slow_n / rest_n, NA_real_),
    high_capture_rate = fifelse(total_slow_n > 0L, high_slow_n / total_slow_n, NA_real_),
    eligible = high_n >= fifelse(scope == "overall", 1000L, 200L) &
      rest_n >= fifelse(scope == "overall", 1000L, 200L) &
      high_days >= 3L & rest_days >= 3L & total_slow_n >= 30L
  )]
  wide[, `:=`(
    pp_diff = 100 * (high_slow_rate - rest_slow_rate),
    rate_ratio = fifelse(is.na(high_slow_rate) | is.na(rest_slow_rate) |
                         (high_slow_n == 0L & rest_slow_n == 0L),
                         NA_real_, high_slow_rate / rest_slow_rate),
    ratio_status = fcase(high_n == 0L | rest_n == 0L, "empty_group",
                         high_slow_n == 0L & rest_slow_n == 0L, "both_zero",
                         rest_slow_n == 0L, "rest_zero_high_positive",
                         default = "finite"),
    # Cross multiplication keeps the exact 1-point and 1.5-fold cases inclusive.
    supported = eligible &
      100 * (as.double(high_slow_n) * rest_n - as.double(rest_slow_n) * high_n) >=
      as.double(high_n) * rest_n &
      2 * high_slow_n * as.double(rest_n) >= 3 * rest_slow_n * as.double(high_n)
  )]
  wide[, status := fcase(!eligible, "insufficient_evidence", supported, "supported",
                          pp_diff < 0, "reverse", default = "below_effect_threshold")]
  wide
}

slow_risk_summarize <- function(truth, pred, assigned) {
  if (!identical(truth$pkg_no, assigned$pkg_no) ||
      !identical(truth$lgs_company_nm, assigned$lgs_company_nm) ||
      !identical(pred, assigned$predicted)) stop("Truth, predictions and bins are misaligned")

  observed <- data.table(lgs_company_nm = assigned$lgs_company_nm,
                         overall = assigned$overall, within_carrier = assigned$carrier,
                         predicted = assigned$predicted, y = truth$y_total_hours,
                         day = as.IDate(truth$pay_time, tz = "UTC"),
                         pre_issue = as.numeric(difftime(truth$issue_time, truth$pay_time, units = "hours")))
  overall <- observed[, slow_risk_group_stats(predicted, y, day, pre_issue), by = .(decile = overall)]
  carriers <- observed[, slow_risk_group_stats(predicted, y, day, pre_issue),
                       by = .(carrier = lgs_company_nm, decile = within_carrier)]
  overall_groups <- observed[, slow_risk_group_stats(predicted, y, day, pre_issue),
                             by = .(group = fifelse(overall == 10L, "high", "rest"))]
  carrier_groups <- observed[, slow_risk_group_stats(predicted, y, day, pre_issue),
                             by = .(carrier = lgs_company_nm,
                                    group = fifelse(within_carrier == 10L, "high", "rest"))]
  names_present <- unique(observed$lgs_company_nm)
  deciles <- rbindlist(list(
    slow_risk_complete_groups(overall, data.table(decile = 1:10), "decile")[
      , `:=`(scope = "overall", carrier = "ALL")],
    slow_risk_complete_groups(carriers, CJ(carrier = names_present, decile = 1:10),
                               c("carrier", "decile"))[, scope := "carrier"]
  ), use.names = TRUE)
  group_names <- c("high", "rest")
  high_rest <- rbindlist(list(
    slow_risk_complete_groups(overall_groups, data.table(group = group_names), "group")[
      , `:=`(scope = "overall", carrier = "ALL")],
    slow_risk_complete_groups(carrier_groups, CJ(carrier = names_present, group = group_names),
                               c("carrier", "group"))[, scope := "carrier"]
  ), use.names = TRUE)
  list(deciles = deciles, high_rest = high_rest, comparisons = slow_risk_compare(high_rest))
}

slow_risk_candidates <- function(p90, p985, bins90, bins985) {
  if (!identical(bins90$pkg_no, bins985$pkg_no) ||
      !identical(bins90$lgs_company_nm, bins985$lgs_company_nm)) {
    stop("Candidates must predict the same ordered packages")
  }
  fields <- c("high_n", "high_share", "high_slow_n", "high_slow_rate", "high_capture_rate", "eligible")
  overall_overlap <- data.table(scope = "overall", carrier = "ALL",
                                high_overlap_n = sum(bins90$overall == 10L & bins985$overall == 10L))
  carrier_overlap <- data.table(carrier = bins90$lgs_company_nm,
                               overlap = bins90$carrier == 10L & bins985$carrier == 10L)[
    , .(high_overlap_n = sum(overlap)), by = carrier][, scope := "carrier"]
  select_fields <- c("scope", "carrier", fields)
  left <- p90[, ..select_fields]
  right <- p985[, ..select_fields]
  setnames(left, fields, paste0("p90_", fields))
  setnames(right, fields, paste0("p985_", fields))
  keys <- c("scope", "carrier")
  candidates <- merge(left, right, by = keys)
  if (nrow(candidates) != nrow(p90) || nrow(candidates) != nrow(p985)) {
    stop("Candidates must report the same scopes and carriers")
  }
  candidates <- merge(candidates, rbindlist(list(overall_overlap, carrier_overlap), use.names = TRUE),
                      by = keys, all.x = TRUE)
  candidates[, `:=`(
    high_rate_diff_pp = 100 * (p985_high_slow_rate - p90_high_slow_rate),
    both_eligible = p90_eligible & p985_eligible
  )]
  candidates[, extra_supported := both_eligible &
    100 * (as.double(p985_high_slow_n) * p90_high_n - as.double(p90_high_slow_n) * p985_high_n) >=
    as.double(p985_high_n) * p90_high_n]
  candidates[, status := fcase(!both_eligible, "insufficient_evidence", extra_supported, "supported",
                                high_rate_diff_pp < 0, "reverse", default = "below_effect_threshold")]
  candidates
}

slow_risk_verdict <- function(comparisons, candidates, folds, seeds) {
  counts <- comparisons[method == "P985",
                        .(fold, seed, scope, carrier, eligible, supported, n_validation,
                          criterion = "P985_support")]
  extras <- candidates[scope == "overall",
                      .(fold, seed, scope, carrier, eligible = both_eligible, supported = extra_supported,
                        n_validation, criterion = "P985_extra_vs_P90")]
  input <- rbindlist(list(counts, extras))
  key <- c("criterion", "scope", "carrier", "fold", "seed")
  if (anyDuplicated(input, by = key) || !all(input$seed %in% seeds) || !all(input$fold %in% folds)) {
    stop("Verdict requires unique results for the specified folds and seeds")
  }
  keys <- key[-length(key)]
  dates <- input[, .(seeds_run = .N, eligible_n = sum(eligible), supported_n = sum(supported),
                     n_validation = max(n_validation)), by = keys]
  grid <- unique(input[, .(criterion, scope, carrier)])[, .(fold = folds),
                                                        by = .(criterion, scope, carrier)]
  dates <- merge(grid, dates, by = keys, all.x = TRUE)
  dates[is.na(seeds_run), `:=`(seeds_run = 0L, eligible_n = 0L, supported_n = 0L, n_validation = 0L)]
  dates[, date_pass := seeds_run == length(seeds) & supported_n >= 2L]
  dates[, repeated_pass := all(date_pass), by = .(criterion, scope, carrier)]
  dates
}

slow_risk_verify_sample <- function(saved, fit, all_ids, expected_n) {
  if (!is.list(saved) || !all(c("pkg_no", "original_row", "fit_position") %in% names(saved)) ||
      !is.integer(saved$original_row) || !is.integer(saved$fit_position) ||
      length(saved$pkg_no) != expected_n || length(saved$original_row) != expected_n ||
      length(saved$fit_position) != expected_n ||
      anyNA(saved$original_row) || anyNA(saved$fit_position) || anyNA(saved$pkg_no) ||
      any(saved$original_row < 1L | saved$original_row > length(all_ids)) ||
      any(saved$fit_position < 1L | saved$fit_position > length(fit)) ||
      anyDuplicated(saved$original_row) || anyDuplicated(saved$pkg_no) ||
      !identical(fit[saved$fit_position], saved$original_row) ||
      !identical(all_ids[saved$original_row], saved$pkg_no)) {
    stop("Saved sample does not match the visible fit rows and source package ID order")
  }
  saved$original_row
}

slow_risk_split <- function(rows, cutoff, start, end) {
  list(history = which(rows$pay_time < cutoff),
       fit = which(rows$pay_time < cutoff & rows$issue_time < cutoff & rows$sign_time < cutoff),
       validation = which(rows$pay_time >= start & rows$pay_time < end))
}
