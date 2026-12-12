# Cross-check 2023 Full models, block tests, and Rao-Scott chi-square against R `survey`
# Run from workspace root:
#   Rscript src/r_check/svyglm_check.R

suppressPackageStartupMessages(library(survey))
# Paths are taken from the repo root: two levels above this script (Rscript --file=), else the working directory
.file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
ROOT <- if (length(.file_arg)) normalizePath(file.path(dirname(.file_arg[1]), "..", "..")) else getwd()

options(survey.lonely.psu = "adjust")
options(width = 160)

cat("========================================================================================\n")
cat("R SURVEY REFERENCE CHECK (CDC YRBS 2023)\n")
cat("========================================================================================\n")
cat(sprintf("R version: %s | survey version: %s\n", R.version.string, as.character(packageVersion("survey"))))
cat(sprintf("options(survey.lonely.psu) = '%s'\n\n", getOption("survey.lonely.psu")))

# 1. Load data and derive exact same columns as src/analysis.py
raw <- read.csv(file.path(ROOT, "outputs/data/yrbs_2023_2025.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(raw) == 30813L)

d23 <- raw[raw$year == 2023, , drop = FALSE]
stopifnot(nrow(d23) == 20103L)

# Verify no missing design variables in 2023
stopifnot(!any(is.na(d23$PSU)), !any(is.na(d23$STRATUM)), !any(is.na(d23$WEIGHT)))

# Derived columns matching analysis.py::load_and_prepare()
d23$pmh_high <- ifelse(!is.na(d23$poor_mental_health), as.numeric(d23$poor_mental_health >= 4), NA_real_)

sm_chr <- rep(NA_character_, nrow(d23))
sm_chr[!is.na(d23$social_media) & d23$social_media == 1] <- "1"
sm_chr[!is.na(d23$social_media) & d23$social_media >= 2 & d23$social_media <= 5] <- "2-5"
sm_chr[!is.na(d23$social_media) & d23$social_media == 6] <- "6"
sm_chr[!is.na(d23$social_media) & d23$social_media == 7] <- "7"
sm_chr[!is.na(d23$social_media) & d23$social_media == 8] <- "8"
d23$sm_grp <- factor(sm_chr, levels = c("1", "2-5", "6", "7", "8"))

d23$sex_f <- ifelse(!is.na(d23$sex), as.numeric(d23$sex == 1), NA_real_)
d23$active_d <- d23$active_days - 1.0

# Reference levels: sleep ref = 5 (8h), grade ref = 1 (9th)
d23$sleep_f <- factor(as.character(d23$sleep), levels = c("5", "1", "2", "3", "4", "6", "7"))
d23$grade_f <- factor(as.character(d23$grade), levels = c("1", "2", "3", "4", "5"))

# Complete-case flags for Full models and Rao-Scott 2-way tables
req_sad <- c("sad_hopeless", "sm_grp", "sex_f", "sleep_f", "cyberbullied", "grade_f", "active_d", "WEIGHT", "STRATUM", "PSU")
req_pmh <- c("pmh_high", "sm_grp", "sex_f", "sleep_f", "cyberbullied", "grade_f", "active_d", "WEIGHT", "STRATUM", "PSU")

d23$cc_sad <- complete.cases(d23[, req_sad])
d23$cc_pmh <- complete.cases(d23[, req_pmh])
d23$cc_chi_sad <- !is.na(d23$sm_grp) & !is.na(d23$sad_hopeless)
d23$cc_chi_pmh <- !is.na(d23$sm_grp) & !is.na(d23$pmh_high)

stopifnot(sum(d23$cc_sad) == 13351L)
stopifnot(sum(d23$cc_pmh) == 10958L)
stopifnot(sum(d23$cc_chi_sad) == 15075L)
stopifnot(sum(d23$cc_chi_pmh) == 11602L)

# Helper to inspect strata / PSU / lonely PSU counts on a data subset
describe_design_counts <- function(df_sub, label) {
  tab <- tapply(df_sub$PSU, df_sub$STRATUM, function(x) length(unique(x)))
  H <- length(tab)
  G <- sum(tab)
  lonely <- names(tab)[tab == 1]
  n_m2 <- sum(tab == 2)
  n_m3 <- sum(tab == 3)
  w_lonely <- if (length(lonely) > 0) sum(df_sub$WEIGHT[as.character(df_sub$STRATUM) %in% lonely]) / sum(df_sub$WEIGHT) * 100 else 0
  cat(sprintf(
    "  %-24s: n=%5d, G=%2d PSUs, H=%2d strata, G-H=%2d, lonely=%d [%s] (%.2f%% wt), m=2:%d, m=3:%d, mean(W)=%.6f\n",
    label, nrow(df_sub), G, H, G - H, length(lonely),
    if (length(lonely) > 0) paste(lonely, collapse = ",") else "none",
    w_lonely, n_m2, n_m3, mean(df_sub$WEIGHT)
  ))
}

cat("--- Design Structure & Lonely-PSU Diagnostics (2023) ---\n")
describe_design_counts(d23, "All 2023")
describe_design_counts(d23[d23$cc_sad, ], "CC Full sad_hopeless")
describe_design_counts(d23[d23$cc_pmh, ], "CC Full pmh_high")
describe_design_counts(d23[d23$cc_chi_sad, ], "CC Chisq sad_hopeless")
describe_design_counts(d23[d23$cc_chi_pmh, ], "CC Chisq pmh_high")

# Build full 2023 survey design (Variant D base)
des_all <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE, data = d23)
cat(sprintf("\n  degf(des_all) = %d\n", degf(des_all)))

# Read statsmodels CSV
py_all <- read.csv(file.path(ROOT, "outputs/r_check/statsmodels_full_2023.csv"), stringsAsFactors = FALSE)

# Map R term names to exact statsmodels term names
r_to_py_term <- c(
  "(Intercept)" = "Intercept",
  "sm_grp2-5"   = "C(sm_grp, Treatment('1'))[T.2-5]",
  "sm_grp6"     = "C(sm_grp, Treatment('1'))[T.6]",
  "sm_grp7"     = "C(sm_grp, Treatment('1'))[T.7]",
  "sm_grp8"     = "C(sm_grp, Treatment('1'))[T.8]",
  "sex_f"       = "sex_f",
  "sleep_f1"    = "C(sleep, Treatment(5.0))[T.1.0]",
  "sleep_f2"    = "C(sleep, Treatment(5.0))[T.2.0]",
  "sleep_f3"    = "C(sleep, Treatment(5.0))[T.3.0]",
  "sleep_f4"    = "C(sleep, Treatment(5.0))[T.4.0]",
  "sleep_f6"    = "C(sleep, Treatment(5.0))[T.6.0]",
  "sleep_f7"    = "C(sleep, Treatment(5.0))[T.7.0]",
  "cyberbullied"= "cyberbullied",
  "grade_f2"    = "C(grade, Treatment(1.0))[T.2.0]",
  "grade_f3"    = "C(grade, Treatment(1.0))[T.3.0]",
  "grade_f4"    = "C(grade, Treatment(1.0))[T.4.0]",
  "grade_f5"    = "C(grade, Treatment(1.0))[T.5.0]",
  "active_d"    = "active_d"
)

# Short display labels
r_short_label <- c(
  "(Intercept)" = "Intercept",
  "sm_grp2-5"   = "SM: 2-5 vs 1",
  "sm_grp6"     = "SM: 6 vs 1",
  "sm_grp7"     = "SM: 7 vs 1",
  "sm_grp8"     = "SM: 8 vs 1",
  "sex_f"       = "Sex: Female vs Male",
  "sleep_f1"    = "Sleep: <=4h vs 8h",
  "sleep_f2"    = "Sleep: 5h vs 8h",
  "sleep_f3"    = "Sleep: 6h vs 8h",
  "sleep_f4"    = "Sleep: 7h vs 8h",
  "sleep_f6"    = "Sleep: 9h vs 8h",
  "sleep_f7"    = "Sleep: >=10h vs 8h",
  "cyberbullied"= "Cyberbullied: Yes vs No",
  "grade_f2"    = "Grade: 10th vs 9th",
  "grade_f3"    = "Grade: 11th vs 9th",
  "grade_f4"    = "Grade: 12th vs 9th",
  "grade_f5"    = "Grade: Other vs 9th",
  "active_d"    = "Active days (+1/wk)"
)

# Helper to fit and compare a model
run_model_check <- function(outcome, cc_col, exp_n, variant, des_obj) {
  fml <- as.formula(paste0(outcome, " ~ sm_grp + sex_f + sleep_f + cyberbullied + grade_f + active_d"))
  fit <- svyglm(fml, design = des_obj, family = quasibinomial())

  n_fit <- nobs(fit)
  stopifnot(n_fit == exp_n)

  df_des <- degf(des_obj)
  df_res <- fit$df.residual

  s <- summary(fit)
  co <- coef(s) # Estimate, Std. Error, t value, Pr(>|t|)
  r_names <- rownames(co)
  stopifnot(all(r_names %in% names(r_to_py_term)), length(r_names) == length(r_to_py_term))

  # Default confint(fit) in survey 4.5 uses ddf = fit$df.residual; also check ddf = degf(des_obj)
  ci_def <- confint(fit)
  ci_des <- confint(fit, ddf = df_des)
  ci_res <- confint(fit, ddf = df_res)
  stopifnot(max(abs(ci_def - ci_res)) < 1e-12)

  py_sub <- py_all[py_all$outcome == outcome, , drop = FALSE]
  py_idx <- match(r_to_py_term[r_names], py_sub$term)
  stopifnot(!any(is.na(py_idx)))
  py_ord <- py_sub[py_idx, , drop = FALSE]

  beta_R <- co[, "Estimate"]
  se_R   <- co[, "Std. Error"]
  p_R    <- co[, "Pr(>|t|)"]
  OR_R   <- exp(beta_R)

  CI_lo_R     <- exp(ci_def[, 1])
  CI_hi_R     <- exp(ci_def[, 2])
  width_R     <- CI_hi_R - CI_lo_R

  CI_lo_R_des <- exp(ci_des[, 1])
  CI_hi_R_des <- exp(ci_des[, 2])
  width_R_des <- CI_hi_R_des - CI_lo_R_des

  beta_py  <- py_ord$coef
  se_py    <- py_ord$se
  OR_py    <- py_ord$OR
  CI_lo_py <- py_ord$CI_lo
  CI_hi_py <- py_ord$CI_hi
  width_py <- CI_hi_py - CI_lo_py
  p_py     <- py_ord$p

  abs_log_diff   <- abs(beta_R - beta_py)
  abs_or_diff    <- abs(OR_R - OR_py)
  se_ratio       <- se_R / se_py
  w_pct_diff_def <- (width_R - width_py) / width_py * 100
  w_pct_diff_des <- (width_R_des - width_py) / width_py * 100

  cat("\n========================================================================================\n")
  cat(sprintf("MODEL: %s | Variant %s | n = %d | degf(design) = %d | fit$df.residual = %d | py_df = %d\n",
              outcome, variant, n_fit, df_des, df_res, py_ord$df[1]))
  cat(sprintf("  t_crit(0.975): R default df.residual=%d (%.5f), R degf=%d (%.5f), Python df=%d (%.5f) [ratio=%.4f]\n",
              df_res, qt(0.975, df_res), df_des, qt(0.975, df_des), py_ord$df[1], qt(0.975, py_ord$df[1]),
              qt(0.975, df_res) / qt(0.975, df_des)))
  cat("========================================================================================\n")

  cat(sprintf("%-23s | %7s %7s %8s | %7s %7s %6s | %7s %7s %7s %7s | %7s %7s\n",
              "Term", "OR_R", "OR_py", "|dOR|", "SE_R", "SE_py", "SE_R/P",
              "W_R(df)", "W_py", "%dW_def", "%dW_des", "p_R", "p_py"))
  cat(paste(rep("-", 132), collapse = ""), "\n")
  for (i in seq_along(r_names)) {
    lbl <- r_short_label[r_names[i]]
    cat(sprintf("%-23s | %7.4f %7.4f %8.2e | %7.5f %7.5f %6.4f | %7.4f %7.4f %+6.2f%% %+6.2f%% | %7.4f %7.4f\n",
                lbl, OR_R[i], OR_py[i], abs_or_diff[i],
                se_R[i], se_py[i], se_ratio[i],
                width_R[i], width_py[i], w_pct_diff_def[i], w_pct_diff_des[i],
                p_R[i], p_py[i]))
  }

  cat("\n  OR [95% CI] comparison (R default df.residual vs R degf vs Python):\n")
  cat(sprintf("  %-23s | %-23s | %-23s | %-23s\n", "Term", "R default (df.resid)", "R (degf)", "Python (df=G-H)"))
  cat("  ", paste(rep("-", 98), collapse = ""), "\n", sep = "")
  for (i in seq_along(r_names)) {
    lbl <- r_short_label[r_names[i]]
    cat(sprintf("  %-23s | %5.2f [%5.2f, %5.2f]   | %5.2f [%5.2f, %5.2f]   | %5.2f [%5.2f, %5.2f]\n",
                lbl,
                OR_R[i], CI_lo_R[i], CI_hi_R[i],
                OR_R[i], CI_lo_R_des[i], CI_hi_R_des[i],
                OR_py[i], CI_lo_py[i], CI_hi_py[i]))
  }

  no_int <- r_names != "(Intercept)"
  n_gt5_def <- sum(abs(w_pct_diff_def[no_int]) >= 5.0)
  n_gt5_des <- sum(abs(w_pct_diff_des[no_int]) >= 5.0)
  cat(sprintf("\n  Summary (%s, Variant %s):\n", outcome, variant))
  cat(sprintf("    max |log OR diff| (all 18 terms)      = %.3e (term: %s)\n",
              max(abs_log_diff), r_short_label[r_names[which.max(abs_log_diff)]]))
  cat(sprintf("    SE_R / SE_py range (all 18 terms)     = [%.4f, %.4f] (min: %s; max: %s)\n",
              min(se_ratio), max(se_ratio),
              r_short_label[r_names[which.min(se_ratio)]],
              r_short_label[r_names[which.max(se_ratio)]]))
  cat(sprintf("    SE_R / SE_py range (17 non-intercept) = [%.4f, %.4f] (min: %s; max: %s)\n",
              min(se_ratio[no_int]), max(se_ratio[no_int]),
              r_short_label[r_names[no_int][which.min(se_ratio[no_int])]],
              r_short_label[r_names[no_int][which.max(se_ratio[no_int])]]))
  cat(sprintf("    CI width %%diff range (R df.resid)     = [%+.2f%%, %+.2f%%] (all); [%+.2f%%, %+.2f%%] (sm_grp); |%%dW|>=5%%: %d/17 non-int\n",
              min(w_pct_diff_def), max(w_pct_diff_def),
              min(w_pct_diff_def[2:5]), max(w_pct_diff_def[2:5]), n_gt5_def))
  cat(sprintf("    CI width %%diff range (R degf)         = [%+.2f%%, %+.2f%%] (all); [%+.2f%%, %+.2f%%] (sm_grp); |%%dW|>=5%%: %d/17 non-int\n",
              min(w_pct_diff_des), max(w_pct_diff_des),
              min(w_pct_diff_des[2:5]), max(w_pct_diff_des[2:5]), n_gt5_des))

  # Block tests for sm_grp
  cat(sprintf("\n  Block tests for ~sm_grp (%s, Variant %s):\n", outcome, variant))
  wt_def <- regTermTest(fit, ~sm_grp)
  wt_des <- regTermTest(fit, ~sm_grp, df = df_des)
  q_blk <- as.numeric(wt_des$df)
  ddf_stata <- df_des - q_blk + 1
  F_stata <- as.numeric(wt_des$Ftest) * ddf_stata / df_des
  p_stata <- pf(F_stata, df1 = q_blk, df2 = ddf_stata, lower.tail = FALSE)
  lrt_satt     <- regTermTest(fit, ~sm_grp, method = "LRT", lrt.approximation = "satterthwaite")
  lrt_satt_des <- regTermTest(fit, ~sm_grp, method = "LRT", lrt.approximation = "satterthwaite", df = df_des)
  lrt_sadd     <- regTermTest(fit, ~sm_grp, method = "LRT")
  lrt_sadd_des <- regTermTest(fit, ~sm_grp, method = "LRT", df = df_des)

  lam <- sort(lrt_satt$lambda, decreasing = TRUE)
  satt_df1 <- sum(lam)^2 / sum(lam^2)
  satt_F   <- as.numeric(lrt_satt$chisq) / sum(lam)

  cat(sprintf("    Wald F (default ddf=fit$df.residual=%d): F(%d, %d) = %.4f, p = %.4f (exact: %.6f)\n",
              wt_def$ddf, wt_def$df, wt_def$ddf, as.numeric(wt_def$Ftest), as.numeric(wt_def$p), as.numeric(wt_def$p)))
  cat(sprintf("    Wald F (ddf=degf(design)=%d)           : F(%d, %d) = %.4f, p = %.4f (exact: %.6f)\n",
              wt_des$ddf, wt_des$df, wt_des$ddf, as.numeric(wt_des$Ftest), as.numeric(wt_des$p), as.numeric(wt_des$p)))
  cat(sprintf("    Wald F (Stata adj. ddf=%d-q+1=%d)      : F(%d, %d) = %.4f, p = %.5f (exact: %.6f)\n",
              df_des, ddf_stata, q_blk, ddf_stata, F_stata, p_stata, p_stata))
  cat(sprintf("    Working LRT (Satterthwaite, ddf=%d)    : 2logLR = %.4f, F(%.2f, %d) = %.4f, p = %.4f (exact: %.6f)\n",
              lrt_satt$ddf, as.numeric(lrt_satt$chisq), satt_df1, lrt_satt$ddf, satt_F,
              as.numeric(lrt_satt$p), as.numeric(lrt_satt$p)))
  cat(sprintf("      lambda = [%s] (mean=%.4f)\n",
              paste(sprintf("%.4f", lam), collapse = ", "), mean(lam)))
  cat(sprintf("    Working LRT (Satterthwaite, ddf=%d)    : 2logLR = %.4f, F(%.2f, %d) = %.4f, p = %.4f (exact: %.6f)\n",
              lrt_satt_des$ddf, as.numeric(lrt_satt_des$chisq), satt_df1, lrt_satt_des$ddf, satt_F,
              as.numeric(lrt_satt_des$p), as.numeric(lrt_satt_des$p)))
  cat(sprintf("    Working LRT (Saddlepoint, ddf=%d)      : 2logLR = %.4f, ddf = %d, p = %.4f (exact: %.6f)\n",
              lrt_sadd$ddf, as.numeric(lrt_sadd$chisq), lrt_sadd$ddf, as.numeric(lrt_sadd$p), as.numeric(lrt_sadd$p)))
  cat(sprintf("    Working LRT (Saddlepoint, ddf=%d)      : 2logLR = %.4f, ddf = %d, p = %.4f (exact: %.6f)\n",
              lrt_sadd_des$ddf, as.numeric(lrt_sadd_des$chisq), lrt_sadd_des$ddf, as.numeric(lrt_sadd_des$p), as.numeric(lrt_sadd_des$p)))

  list(
    outcome = outcome,
    variant = variant,
    max_log_diff = max(abs_log_diff),
    se_ratio_min = min(se_ratio),
    se_ratio_max = max(se_ratio),
    se_ratio_noint_min = min(se_ratio[no_int]),
    se_ratio_noint_max = max(se_ratio[no_int]),
    w_pct_def_min = min(w_pct_diff_def),
    w_pct_def_max = max(w_pct_diff_def),
    w_pct_des_min = min(w_pct_diff_des),
    w_pct_des_max = max(w_pct_diff_des),
    se_R = se_R,
    width_R = width_R,
    r_names = r_names
  )
}

# Variant D: domain subset of full 2023 design
des_D_sad <- subset(des_all, cc_sad)
des_D_pmh <- subset(des_all, cc_pmh)

# Variant F: filtered complete-case design (matches Python)
des_F_sad <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE, data = d23[d23$cc_sad, , drop = FALSE])
des_F_pmh <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE, data = d23[d23$cc_pmh, , drop = FALSE])

res_list <- list(
  D_sad = run_model_check("sad_hopeless", "cc_sad", 13351L, "D", des_D_sad),
  F_sad = run_model_check("sad_hopeless", "cc_sad", 13351L, "F", des_F_sad),
  D_pmh = run_model_check("pmh_high",     "cc_pmh", 10958L, "D", des_D_pmh),
  F_pmh = run_model_check("pmh_high",     "cc_pmh", 10958L, "F", des_F_pmh)
)

# Overall summary across outcomes per variant
cat("\n========================================================================================\n")
cat("OVERALL SUMMARY ACROSS BOTH OUTCOMES (ALL 18 TERMS PER MODEL)\n")
cat("========================================================================================\n")
cat(sprintf("Overall max |log OR diff| across all 4 fits = %.3e\n",
            max(sapply(res_list, function(x) x$max_log_diff))))
cat(sprintf("Variant D: SE_R / SE_py range = [%.4f, %.4f] (all); [%.4f, %.4f] (non-intercept)\n",
            min(res_list$D_sad$se_ratio_min, res_list$D_pmh$se_ratio_min),
            max(res_list$D_sad$se_ratio_max, res_list$D_pmh$se_ratio_max),
            min(res_list$D_sad$se_ratio_noint_min, res_list$D_pmh$se_ratio_noint_min),
            max(res_list$D_sad$se_ratio_noint_max, res_list$D_pmh$se_ratio_noint_max)))
cat(sprintf("Variant F: SE_R / SE_py range = [%.4f, %.4f] (all); [%.4f, %.4f] (non-intercept)\n",
            min(res_list$F_sad$se_ratio_min, res_list$F_pmh$se_ratio_min),
            max(res_list$F_sad$se_ratio_max, res_list$F_pmh$se_ratio_max),
            min(res_list$F_sad$se_ratio_noint_min, res_list$F_pmh$se_ratio_noint_min),
            max(res_list$F_sad$se_ratio_noint_max, res_list$F_pmh$se_ratio_noint_max)))

# Exact D vs F comparison across both outcomes
d_se_sad <- abs(res_list$D_sad$se_R - res_list$F_sad$se_R)
d_se_pmh <- abs(res_list$D_pmh$se_R - res_list$F_pmh$se_R)
d_w_sad_relD <- abs(res_list$D_sad$width_R - res_list$F_sad$width_R) / res_list$D_sad$width_R * 100
d_w_pmh_relD <- abs(res_list$D_pmh$width_R - res_list$F_pmh$width_R) / res_list$D_pmh$width_R * 100
d_w_sad_relF <- abs(res_list$D_sad$width_R - res_list$F_sad$width_R) / res_list$F_sad$width_R * 100
d_w_pmh_relF <- abs(res_list$D_pmh$width_R - res_list$F_pmh$width_R) / res_list$F_pmh$width_R * 100
idx_se_sad <- which.max(d_se_sad)
idx_se_pmh <- which.max(d_se_pmh)
idx_w_sad  <- which.max(d_w_sad_relD)
idx_w_pmh  <- which.max(d_w_pmh_relD)
cat(sprintf("D vs F max |SE_D - SE_F|: sad = %.5f (%s); pmh = %.5f (%s)\n",
            d_se_sad[idx_se_sad], r_short_label[res_list$D_sad$r_names[idx_se_sad]],
            d_se_pmh[idx_se_pmh], r_short_label[res_list$D_pmh$r_names[idx_se_pmh]]))
cat(sprintf("D vs F max rel CI width diff (|W_D-W_F|/W_D): sad = %.2f%% (%s; /W_F = %.2f%%); pmh = %.2f%% (%s; /W_F = %.2f%%)\n",
            d_w_sad_relD[idx_w_sad], r_short_label[res_list$D_sad$r_names[idx_w_sad]], d_w_sad_relF[idx_w_sad],
            d_w_pmh_relD[idx_w_pmh], r_short_label[res_list$D_pmh$r_names[idx_w_pmh]], d_w_pmh_relF[idx_w_pmh]))

# =========================================================================================
# RAO-SCOTT CHI-SQUARE TESTS (svychisq): 2nd-order F and 1st-order Chisq
# =========================================================================================
cat("\n========================================================================================\n")
cat("RAO-SCOTT CHI-SQUARE TESTS (survey::svychisq, 2023)\n")
cat("========================================================================================\n")

des_D_chi_sad <- subset(des_all, cc_chi_sad)
des_F_chi_sad <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE,
                           data = d23[d23$cc_chi_sad, , drop = FALSE])
des_D_chi_pmh <- subset(des_all, cc_chi_pmh)
des_F_chi_pmh <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE,
                           data = d23[d23$cc_chi_pmh, , drop = FALSE])

run_chisq_check <- function(outcome, des_obj, label, exp_n) {
  fml <- as.formula(paste0("~sm_grp + ", outcome))
  n_obs <- sum(weights(des_obj) > 0)
  stopifnot(n_obs == exp_n)
  rs_F  <- svychisq(fml, des_obj, statistic = "F")
  rs_X2 <- svychisq(fml, des_obj, statistic = "Chisq")

  # Note: svychisq(statistic="Chisq") stores unadjusted working Pearson X2_P in $statistic,
  # while computing p.value from X2_RS1 = X2_P / dbar = q * F (q = 4).
  X2_P   <- as.numeric(rs_X2$statistic)
  q_df   <- as.numeric(rs_X2$parameter)
  F_val  <- as.numeric(rs_F$statistic)
  X2_RS1 <- q_df * F_val
  dbar   <- X2_P / X2_RS1
  stopifnot(abs(pchisq(X2_RS1, df = q_df, lower.tail = FALSE) - as.numeric(rs_X2$p.value)) < 1e-12)

  # Cross-check: linear-contrast p0 parameterization on R's exact Taylor V matrix (matches extra_tests.py)
  fsat <- as.formula(paste0("~interaction(factor(sm_grp), factor(", outcome, ")) - 1"))
  mm <- model.matrix(fsat, model.frame(fsat, model.frame(des_obj)))
  mean2 <- svymean(mm, des_obj)
  V <- attr(mean2, "var")
  p <- as.numeric(mean2)
  pmat <- matrix(p, nrow = 5L, ncol = 2L)
  pr <- rowSums(pmat); pc <- colSums(pmat)
  p0 <- as.vector(outer(pr, pc))
  J <- matrix(0, nrow = 4L, ncol = 10L)
  for (r in 1:4) {
    mat <- matrix(0, 5L, 2L)
    mat[r, 1] <- mat[r, 1] + 1
    mat[r, ]  <- mat[r, ] - pc[1]
    mat[, 1]  <- mat[, 1] - pr[r]
    J[r, ] <- as.vector(mat)
  }
  Vsrs_p0 <- (diag(p0) - outer(p0, p0)) / n_obs
  Delta_lin <- solve(J %*% Vsrs_p0 %*% t(J), J %*% V %*% t(J))
  eigs_lin <- sort(Re(eigen(Delta_lin, only.values = TRUE)$values), decreasing = TRUE)
  dbar_lin <- mean(eigs_lin)
  X2_RS1_lin <- X2_P / dbar_lin
  ndf_lin <- sum(eigs_lin)^2 / sum(eigs_lin^2)
  ddf_lin <- ndf_lin * degf(des_obj)
  F_lin <- X2_P / sum(eigs_lin)
  p_lin <- pf(F_lin, ndf_lin, ddf_lin, lower.tail = FALSE)

  cat(sprintf("\n--- %s (n=%d, degf=%d) ---\n", label, n_obs, degf(des_obj)))
  cat(sprintf("  1st-order (Chisq): working X2_P = %.4f, dbar = %.4f, X2_RS1(%.0f) = %.4f, p = %.6g\n",
              X2_P, dbar, q_df, X2_RS1, as.numeric(rs_X2$p.value)))
  cat(sprintf("  2nd-order (F)    : F(%.2f, %.1f) = %.4f [exact ndf=%.4f, ddf=%.4f], p = %.6g\n",
              as.numeric(rs_F$parameter["ndf"]), as.numeric(rs_F$parameter["ddf"]),
              F_val, as.numeric(rs_F$parameter["ndf"]), as.numeric(rs_F$parameter["ddf"]),
              as.numeric(rs_F$p.value)))
  cat(sprintf("  [Diagnostic: R V with linear-contrast p0] dbar=%.4f, X2_RS1=%.4f, F(%.2f, %.1f)=%.4f, p=%.6g\n",
              dbar_lin, X2_RS1_lin, ndf_lin, ddf_lin, F_lin, p_lin))
}

run_chisq_check("sad_hopeless", des_D_chi_sad, "Variant D (domain): sm_grp x sad_hopeless", 15075L)
run_chisq_check("sad_hopeless", des_F_chi_sad, "Variant F (filtered): sm_grp x sad_hopeless", 15075L)
run_chisq_check("pmh_high",     des_D_chi_pmh, "Variant D (domain): sm_grp x pmh_high", 11602L)
run_chisq_check("pmh_high",     des_F_chi_pmh, "Variant F (filtered): sm_grp x pmh_high", 11602L)
