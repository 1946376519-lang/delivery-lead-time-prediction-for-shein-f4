library(data.table)
source("R/data.R")
source("R/model.R")
source("R/scoring.R")
source("R/experiment.R")
source("R/slow_risk.R")

slow_risk_design <- function() {
  data.table(
    fold = c("dev1", "dev2", "holdout"),
    training_cutoff = as.IDate(c("2026-08-11", "2026-08-20", "2026-08-29")),
    validation_start = as.IDate(c("2026-08-25", "2026-09-03", "2026-09-12")),
    validation_end = as.IDate(c("2026-09-02", "2026-09-11", "2026-09-20")),
    expected_fit_n = c(312039L, 1345808L, 2334739L),
    expected_validation_n = c(797033L, 899162L, 904093L)
  )
}

slow_risk_utc <- function(x) format(x, "%Y-%m-%dT%H:%M:%OS3Z", tz = "UTC")

slow_risk_time_record <- function(rows, index, spec, cohort, seed = NA_integer_) {
  record <- rows[index, .(pay_time, issue_time, sign_time)]
  cutoff <- as.POSIXct(as.character(spec$training_cutoff), tz = "UTC")
  start <- as.POSIXct(as.character(spec$validation_start), tz = "UTC")
  end <- as.POSIXct(as.character(spec$validation_end + 1L), tz = "UTC")
  violations <- if (cohort == "validation") {
    sum(record$pay_time < start | record$pay_time >= end)
  } else {
    sum(record$pay_time >= cutoff | record$issue_time >= cutoff | record$sign_time >= cutoff)
  }
  data.table(fold = spec$fold, seed = seed, cohort = cohort, n = nrow(record),
             training_cutoff = spec$training_cutoff, validation_start = spec$validation_start,
             validation_end = spec$validation_end, validation_end_exclusive = spec$validation_end + 1L,
             min_pay = slow_risk_utc(min(record$pay_time)), max_pay = slow_risk_utc(max(record$pay_time)),
             min_issue = slow_risk_utc(min(record$issue_time)), max_issue = slow_risk_utc(max(record$issue_time)),
             min_sign = slow_risk_utc(min(record$sign_time)), max_sign = slow_risk_utc(max(record$sign_time)),
             violations = violations)
}

slow_risk_maturity <- function(rows, split, spec) {
  history <- rows[split$history, .(carrier = lgs_company_nm)]
  history[, label_available := split$history %in% split$fit]
  counts <- function(available) {
    list(n_history = length(available), n_available = sum(available),
         n_unavailable = sum(!available), available_rate = mean(available))
  }
  rbindlist(list(
    history[, counts(label_available)][, `:=`(scope = "overall", carrier = "ALL")],
    history[, counts(label_available), by = carrier][, scope := "carrier"]
  ), use.names = TRUE)[, `:=`(fold = spec$fold, training_cutoff = spec$training_cutoff)]
}

slow_risk_fit_tail <- function(rows, index, carriers, spec, cohort, seed = NA_integer_) {
  visible <- rows[index, .(carrier = lgs_company_nm, y = y_total_hours)]
  stats <- function(y) {
    q <- slow_risk_quantile(y, c(90, 97, 98.5))
    list(n = length(y), actual_max = max(y), actual_p90 = q[1L], actual_p97 = q[2L],
         actual_p985 = q[3L], gt240_n = sum(y > 240), gt336_n = sum(y > 336), gt480_n = sum(y > 480))
  }
  rbindlist(list(
    visible[, stats(y)][, `:=`(scope = "overall", carrier = "ALL")],
    slow_risk_complete_groups(visible[, stats(y), by = carrier],
                              data.table(carrier = carriers), "carrier")[, scope := "carrier"]
  ), use.names = TRUE)[, `:=`(fold = spec$fold, training_cutoff = spec$training_cutoff,
                             cohort = cohort, seed = seed)]
}

slow_risk_main <- function(args = commandArgs(trailingOnly = TRUE)) {
  if (length(args) != 2L) stop("Usage: Rscript run_slow_risk.R DATA_DIR EMPTY_RESULTS_DIR")
  out <- args[2L]
  if (dir.exists(out) && length(list.files(out, all.files = TRUE, no.. = TRUE))) {
    stop("Output must be empty")
  }
  if (!dir.exists(out) && !dir.create(out, recursive = TRUE)) stop("Could not create output directory")
  out <- normalizePath(out, winslash = "/", mustWork = TRUE)

  started <- Sys.time()
  completed <- FALSE
  log <- file(file.path(out, "run.log"), open = "wt")
  sink(log, split = TRUE)
  on.exit({
    fwrite(data.table(completed = completed, exit_code = if (completed) 0L else 1L,
                     started_utc = slow_risk_utc(started), ended_utc = slow_risk_utc(Sys.time()),
                     seconds = as.numeric(difftime(Sys.time(), started, units = "secs"))),
           file.path(out, "run_status.csv"))
    writeLines(capture.output(sessionInfo()), file.path(out, "session-info.txt"))
    sink()
    close(log)
  })
  log_step <- function(...) {
    cat(slow_risk_utc(Sys.time()), ..., "\n")
    flush(log)
    flush.console()
  }
  write_table <- function(table, name, append = FALSE) {
    path <- file.path(out, paste0(name, ".csv"))
    fwrite(table, path, na = "NA", append = append && file.exists(path))
  }
  manifest_file <- function(paths) {
    result <- data.table(file = paths, bytes = file.info(paths)$size,
                         md5 = unname(tools::md5sum(paths)), sha256 = unname(tools::sha256sum(paths)))
    stopifnot(!anyNA(result))
    result
  }
  artifact <- function(object, name, fold, seed = NA_integer_, method = NA_character_) {
    saveRDS(object, file.path(out, name))
    info <- manifest_file(file.path(out, name))
    info[, `:=`(file = name, fold = fold, seed = seed, method = method, n = nrow(object))]
    write_table(info, "artifact_manifest", append = TRUE)
  }

  tryCatch({
    log_step("Slow-risk experiment started")
    design <- slow_risk_design()
    seeds <- 20261117:20261119
    methods <- c(P90 = .90, P985 = .985)
    nrounds <- 120L
    threads <- 8L
    sample_n <- 300000L
    setDTthreads(threads)
    main_groups <- c("core_time", "logistics", "geography", "package")
    main_columns <- feature_specs()$main
    stopifnot(length(main_columns) == 22L)

    writeLines(c(paste(commandArgs(), collapse = " "), paste0("R_LIBS_USER=", Sys.getenv("R_LIBS_USER")),
                 paste0("LC_ALL=", Sys.getenv("LC_ALL")), paste0("Working directory=", getwd())),
               file.path(out, "command.txt"))
    write_table(design, "design")
    dput(list(design = as.data.frame(design), seeds = seeds, alpha = methods, sample_n = sample_n,
              nrounds = nrounds, threads = threads, features = main_columns,
              objective = "quantile", learning_rate = 0.06, num_leaves = 31L,
              min_data_in_leaf = 80L, deterministic = TRUE, force_col_wise = TRUE,
              prediction_lower_bound = 1e-6, label_threshold_hours = c(240, 336, 480),
              main_threshold_hours = 336, min_payment_days = 3L, min_slow_cases = 30L,
              min_group_n = c(overall = 1000L, carrier = 200L), min_pp_diff = 1,
              min_rate_ratio = 1.5, min_seeds_per_date = 2L),
         file.path(out, "locked_config.R"))

    sources <- c("R/data.R", "R/model.R", "R/scoring.R", "R/experiment.R", "R/slow_risk.R",
                 "run_slow_risk.R", "tests/test_slow_risk.R", "AGENTS.md",
                 "docs/research-principles.md", "docs/slow-risk-protocol.md",
                 "docs/superpowers/plans/2026-11-18-slow-risk.md")
    snapshot <- file.path(out, "executed_source")
    source_manifest <- manifest_file(sources)
    for (file in sources) {
      target <- file.path(snapshot, file)
      dir.create(dirname(target), recursive = TRUE, showWarnings = FALSE)
      stopifnot(file.copy(file, target))
    }
    stopifnot(identical(source_manifest$sha256, unname(tools::sha256sum(file.path(snapshot, sources)))))
    write_table(source_manifest, "source_manifest")

    sample_dir <- "../shein-f4-controlled-sample-results"
    manifest_path <- file.path(sample_dir, "sample_manifest.csv")
    status_path <- file.path(sample_dir, "run_status.csv")
    sample_manifest <- fread(manifest_path)
    sample_status <- fread(status_path)
    stopifnot(nrow(sample_status) == 1L, sample_status$completed, sample_status$exit_code == 0L)
    expected_sha <- "cc0f25569dd728de613753a85489d463cbce0f607fc9eb0bf76184ca991587b1"
    input <- normalizePath(file.path(args[1L], "train_202608_0920.csv"), winslash = "/", mustWork = TRUE)
    log_step("Verifying official input SHA256")
    input_info <- file.info(input)
    data_manifest <- data.table(path = input, bytes = input_info$size, modified_utc = slow_risk_utc(input_info$mtime),
                                sha256 = unname(tools::sha256sum(input)), expected_sha256 = expected_sha)
    data_manifest[, matches_expected := tolower(sha256) == expected_sha256]
    write_table(data_manifest, "data_manifest")
    stopifnot(isTRUE(data_manifest$matches_expected))
    write_table(manifest_file(c(manifest_path, status_path)), "reference_manifest")

    log_step("Reading official input")
    rows <- read_f4_train(dirname(input))
    stopifnot(identical(file.info(input)[, c("size", "mtime")], input_info[, c("size", "mtime")]))
    quality <- data.table(
      n_source = nrow(rows),
      duplicate_ids = sum(duplicated(rows$pkg_no)),
      missing_ids = sum(is.na(rows$pkg_no) | !nzchar(trimws(rows$pkg_no))),
      missing_time = sum(is.na(rows$pay_time) | is.na(rows$issue_time) | is.na(rows$sign_time)),
      missing_carrier = sum(is.na(rows$lgs_company_nm) | !nzchar(trimws(rows$lgs_company_nm))),
      nonpositive_or_invalid_actual = sum(!is.finite(rows$y_total_hours) | rows$y_total_hours <= 0),
      out_of_order_time = sum(rows$pay_time > rows$issue_time | rows$issue_time > rows$sign_time, na.rm = TRUE),
      rows_removed = 0L
    )
    write_table(quality, "data_quality")
    stopifnot(all(unlist(quality[, -1L]) == 0L))

    splits <- list()
    verified <- list()
    # Audit all nine persisted samples before any model fitting begins.
    for (i in seq_len(nrow(design))) {
      spec <- design[i]
      fn <- spec$fold
      split <- slow_risk_split(rows,
        as.POSIXct(as.character(spec$training_cutoff), tz = "UTC"),
        as.POSIXct(as.character(spec$validation_start), tz = "UTC"),
        as.POSIXct(as.character(spec$validation_end + 1L), tz = "UTC"))
      splits[[fn]] <- split
      stopifnot(length(split$fit) == spec$expected_fit_n,
                length(split$validation) == spec$expected_validation_n,
                !any(split$fit %in% split$validation))
      audit <- rbindlist(list(slow_risk_time_record(rows, split$fit, spec, "full_fit"),
                              slow_risk_time_record(rows, split$validation, spec, "validation")))
      write_table(audit, "time_audit", append = TRUE)
      stopifnot(all(audit$violations == 0L))
      maturity <- slow_risk_maturity(rows, split, spec)
      stopifnot(maturity[scope == "overall", n_available] == spec$expected_fit_n)
      write_table(maturity, "training_maturity", append = TRUE)
      carriers <- maturity[scope == "carrier", carrier]
      write_table(slow_risk_fit_tail(rows, split$fit, carriers, spec, "full_fit"),
                  "training_visibility", append = TRUE)
      for (sd in seeds) {
        key <- paste(fn, sd, sep = "_")
        sample_file <- file.path(sample_dir, paste0("sample_original_", key, ".rds"))
        ids_file <- file.path(sample_dir, paste0("sample_ids_original_", key, ".txt"))
        records <- manifest_file(c(sample_file, ids_file))
        expected <- sample_manifest[schedule == "original" & fold == fn & seed == sd]
        stopifnot(nrow(expected) == 1L, expected$n_sample == sample_n,
                  identical(records$md5, c(expected$rds_md5, expected$id_order_md5)))
        saved <- readRDS(sample_file)
        index <- slow_risk_verify_sample(saved, split$fit, rows$pkg_no, sample_n)
        stopifnot(identical(enc2utf8(saved$pkg_no), readLines(ids_file, encoding = "UTF-8")))
        verified[[key]] <- index
        audit <- slow_risk_time_record(rows, index, spec, "sample_fit", sd)
        write_table(audit, "time_audit", append = TRUE)
        stopifnot(all(audit$violations == 0L))
        write_table(slow_risk_fit_tail(rows, index, carriers, spec, "sample_fit", sd),
                    "training_visibility", append = TRUE)
        write_table(data.table(fold = fn, seed = sd, n_sample = length(index),
          sample_rds = sample_file, sample_rds_md5 = records$md5[1L], sample_rds_sha256 = records$sha256[1L],
          id_order_file = ids_file, id_order_md5 = records$md5[2L], id_order_sha256 = records$sha256[2L],
          source_id_order_verified = TRUE, visible_fit_positions_verified = TRUE),
          "sample_manifest", append = TRUE)
      }
      log_step("Audited data and three persisted samples", fn)
    }

    log_step("Starting frozen model comparisons")
    visible_cols <- setdiff(names(rows), c("sign_time", "y_total_hours"))
    truth_cols <- c("pkg_no", "lgs_company_nm", "pay_time", "issue_time", "sign_time", "y_total_hours")
    all_comparisons <- list()
    all_candidates <- list()
    for (i in seq_len(nrow(design))) {
      spec <- design[i]
      fn <- spec$fold
      validation_index <- splits[[fn]]$validation
      valid_features <- make_features(rows[validation_index, ..visible_cols], main_groups)
      stopifnot(identical(names(valid_features), main_columns))
      truth <- rows[validation_index, ..truth_cols]
      artifact(truth, paste0("truth_", fn, ".rds"), fn)
      packages <- rows[validation_index, .(pkg_no, lgs_company_nm)]
      stamp <- function(table, seed) {
        table[, `:=`(fold = fn, seed = seed, validation_start = spec$validation_start,
                     validation_end = spec$validation_end)]
      }
      for (sd in seeds) {
        key <- paste(fn, sd, sep = "_")
        index <- verified[[key]]
        fit_features <- make_features(rows[index, ..visible_cols], main_groups)
        target <- rows$y_total_hours[index]
        stopifnot(identical(names(fit_features), main_columns), nrow(fit_features) == sample_n)
        pred <- list()
        for (method in names(methods)) {
          fit_started <- Sys.time()
          log_step("Fitting", key, method, "alpha", methods[[method]])
          model <- train_quantile(fit_features, target, alpha = methods[[method]],
                                  nrounds = nrounds, threads = threads, seed = sd)
          pred[[method]] <- predict_quantile(model, valid_features)
          stopifnot(length(pred[[method]]) == nrow(packages), all(is.finite(pred[[method]]) & pred[[method]] >= 1e-6))
          artifact(data.table(pkg_no = packages$pkg_no, pred_hours = pred[[method]]),
                   paste0("prediction_", key, "_", method, ".rds"), fn, sd, method)
          write_table(stamp(data.table(method = method, alpha = methods[[method]], n_train = length(target),
            n_prediction = length(pred[[method]]), started_utc = slow_risk_utc(fit_started),
            ended_utc = slow_risk_utc(Sys.time()),
            seconds = as.numeric(difftime(Sys.time(), fit_started, units = "secs"))), sd),
            "fit_runs", append = TRUE)
          rm(model)
          invisible(gc())
        }
        artifact(as.data.table(c(list(pkg_no = packages$pkg_no), pred)),
                 paste0("predictions_", key, ".rds"), fn, sd)
        # Construct both candidates' groups using predictions and carriers alone.
        bins <- lapply(pred, function(p) slow_risk_assign(packages, p))
        comparisons <- list()
        pre_issue <- valid_features$pay_to_issue_hours
        for (method in names(methods)) {
          result <- slow_risk_summarize(truth, pred[[method]], bins[[method]])
          write_table(stamp(result$deciles[, method := method], sd), "deciles", append = TRUE)
          write_table(stamp(result$high_rest[, method := method], sd), "high_rest", append = TRUE)
          cmp <- result$comparisons[, `:=`(method = method, n_validation = high_n + rest_n)]
          comparisons[[method]] <- stamp(cmp, sd)
          write_table(comparisons[[method]], "comparisons", append = TRUE)

          score <- score_predictions(truth, data.table(pkg_no = packages$pkg_no, pred_hours = pred[[method]]))
          totals <- as.data.table(score$summary)[, method := method]
          providers <- as.data.table(score$providers)[, method := method]
          write_table(stamp(totals, sd), "scores", append = TRUE)
          write_table(stamp(providers, sd), "score_providers", append = TRUE)
        }
        pair <- slow_risk_candidates(comparisons$P90, comparisons$P985, bins$P90, bins$P985)
        pair <- stamp(pair[comparisons$P90, on = .(scope, carrier), n_validation := i.n_validation], sd)
        write_table(pair, "candidate_comparisons", append = TRUE)
        diagnostics <- data.table(
          carrier = packages$lgs_company_nm, raw_crossed = pred$P985 < pred$P90,
          p90_pred_below_pre_issue = pred$P90 < pre_issue, p985_pred_below_pre_issue = pred$P985 < pre_issue)
        diagnostic_counts <- function(crossed, p90, p985) {
          list(n = length(crossed), p985_below_p90_n = sum(crossed),
               p90_below_pre_issue_n = sum(p90), p985_below_pre_issue_n = sum(p985))
        }
        diagnostic <- rbindlist(list(
          diagnostics[, diagnostic_counts(raw_crossed, p90_pred_below_pre_issue, p985_pred_below_pre_issue)
                      ][, `:=`(scope = "overall", carrier = "ALL")],
          diagnostics[, diagnostic_counts(raw_crossed, p90_pred_below_pre_issue, p985_pred_below_pre_issue),
                      by = carrier][, scope := "carrier"]
        ), use.names = TRUE)
        write_table(stamp(diagnostic, sd), "prediction_diagnostics", append = TRUE)
        all_comparisons[[key]] <- rbindlist(comparisons)
        all_candidates[[key]] <- pair
        log_step("Saved raw predictions and complete statistics", key)
        rm(fit_features, target, pred, bins, comparisons, diagnostics)
        invisible(gc())
      }
      rm(valid_features, truth, packages)
      invisible(gc())
    }

    verdict <- slow_risk_verdict(rbindlist(all_comparisons), rbindlist(all_candidates), design$fold, seeds)
    verdict[design, on = "fold", `:=`(validation_start = i.validation_start, validation_end = i.validation_end)]
    write_table(verdict, "verdict")
    completion <- fread(file.path(out, "fit_runs.csv"))
    stopifnot(nrow(completion) == 18L, uniqueN(completion, by = c("fold", "seed", "method")) == 18L)
    completed <- TRUE
    log_step("Completed 18 frozen fits")
  }, error = function(e) {
    log_step("FAILED", conditionMessage(e))
    writeLines(c(slow_risk_utc(Sys.time()), conditionMessage(e),
                 paste(deparse(conditionCall(e)), collapse = " ")), file.path(out, "FAILED.txt"))
    stop(e)
  })
}

if (sys.nframe() == 0L) slow_risk_main()
