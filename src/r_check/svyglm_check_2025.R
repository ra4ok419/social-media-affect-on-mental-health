# Cross-check 2025 Full models and sm_grp block Wald test against R `survey`.
# Run from repo root: Rscript src/r_check/svyglm_check_2025.R
# Needs outputs/r_check/statsmodels_full_2025.csv (python src/r_check/export_statsmodels_2025.py)
suppressPackageStartupMessages(library(survey))
# Paths are taken from the repo root: two levels above this script (Rscript --file=), else the working directory
.file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
ROOT <- if (length(.file_arg)) normalizePath(file.path(dirname(.file_arg[1]), "..", "..")) else getwd()
options(survey.lonely.psu = "adjust", width = 160)
cat(sprintf("R %s | survey %s | lonely.psu = '%s'\n", R.version.string, as.character(packageVersion("survey")), getOption("survey.lonely.psu")))
cat("Variance: Taylor linearisation, svydesign(ids=~PSU, strata=~STRATUM, weights=~WEIGHT, nest=TRUE) on FULL 2025 wave; domain = complete cases via subset().\n")
cat("svyglm quasibinomial; t-based inference.\n")

raw <- read.csv(file.path(ROOT, "outputs/data/yrbs_2023_2025.csv"), stringsAsFactors = FALSE)
d <- raw[raw$year == 2025, , drop = FALSE]
stopifnot(nrow(d) == 10710L, !any(is.na(d[, c("PSU", "STRATUM", "WEIGHT")])))
d$pmh_high <- ifelse(!is.na(d$poor_mental_health), as.numeric(d$poor_mental_health >= 4), NA_real_)
sm <- rep(NA_character_, nrow(d)); s <- d$social_media
sm[!is.na(s) & s == 1] <- "1"; sm[!is.na(s) & s >= 2 & s <= 5] <- "2-5"
sm[!is.na(s) & s == 6] <- "6"; sm[!is.na(s) & s == 7] <- "7"; sm[!is.na(s) & s == 8] <- "8"
d$sm_grp <- factor(sm, levels = c("1", "2-5", "6", "7", "8"))
d$sex_f <- ifelse(!is.na(d$sex), as.numeric(d$sex == 1), NA_real_)
d$active_d <- d$active_days - 1
d$sleep_f <- factor(as.character(d$sleep), levels = c("5", "1", "2", "3", "4", "6", "7"))
d$grade_f <- factor(as.character(d$grade), levels = as.character(1:5))

py <- read.csv(file.path(ROOT, "outputs/r_check/statsmodels_full_2025.csv"), stringsAsFactors = FALSE)
map <- c("(Intercept)" = "Intercept",
  "sm_grp2-5" = "C(sm_grp, Treatment('1'))[T.2-5]", "sm_grp6" = "C(sm_grp, Treatment('1'))[T.6]",
  "sm_grp7" = "C(sm_grp, Treatment('1'))[T.7]", "sm_grp8" = "C(sm_grp, Treatment('1'))[T.8]",
  "sex_f" = "sex_f", "cyberbullied" = "cyberbullied", "active_d" = "active_d")
for (k in c(1, 2, 3, 4, 6, 7)) map[paste0("sleep_f", k)] <- sprintf("C(sleep, Treatment(5.0))[T.%d.0]", k)
for (k in 2:5) map[paste0("grade_f", k)] <- sprintf("C(grade, Treatment(1.0))[T.%d.0]", k)

for (out in c("sad_hopeless", "pmh_high")) {
  req <- c(out, "sm_grp", "sex_f", "sleep_f", "cyberbullied", "grade_f", "active_d")
  d$cc <- complete.cases(d[, req])
  des <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE, data = d)
  desc <- subset(des, cc)
  fit <- svyglm(as.formula(paste0(out, " ~ sm_grp + sex_f + sleep_f + cyberbullied + grade_f + active_d")),
                design = desc, family = quasibinomial())
  p <- py[py$outcome == out, ]
  stopifnot(nobs(fit) == p$n[1], all(names(coef(fit)) %in% names(map)))
  pdf <- p$df[1]
  co <- coef(summary(fit)); nm <- rownames(co)
  pp <- p[match(map[nm], p$term), ]
  ci_py_df <- confint(fit, ddf = pdf)            # R estimates with Python's df = G - H
  ci_def <- confint(fit)                          # R default df.residual
  cat(sprintf("\n=== %s | n=%d | degf(subset design)=%d | fit$df.residual=%d | Python df=G-H=%d ===\n",
              out, nobs(fit), degf(desc), fit$df.residual, pdf))
  cat(sprintf("%-14s %8s %8s %9s | %7s %7s | %-22s %-22s %-22s | %8s %8s\n", "term", "OR_R", "OR_py", "|dlogOR|", "SE_R", "SE_py",
              "CI R (df=py)", "CI R (df.resid)", "CI py", "p_R", "p_py"))
  for (i in seq_along(nm)) {
    cat(sprintf("%-14s %8.4f %8.4f %9.1e | %7.4f %7.4f | %5.2f [%5.2f, %5.2f]      %5.2f [%5.2f, %5.2f]      %5.2f [%5.2f, %5.2f]      | %8.4f %8.4f\n",
      nm[i], exp(co[i, 1]), pp$OR[i], abs(co[i, 1] - pp$coef[i]), co[i, 2], pp$se[i],
      exp(co[i, 1]), exp(ci_py_df[i, 1]), exp(ci_py_df[i, 2]),
      exp(co[i, 1]), exp(ci_def[i, 1]), exp(ci_def[i, 2]),
      pp$OR[i], pp$CI_lo[i], pp$CI_hi[i], co[i, 4], pp$p[i]))
  }
  cat(sprintf("max |dlogOR| = %.2e ; SE_R/SE_py range = [%.4f, %.4f]\n", max(abs(co[, 1] - pp$coef)),
              min(co[, 2] / pp$se), max(co[, 2] / pp$se)))
  w1 <- regTermTest(fit, ~sm_grp, df = pdf)
  w0 <- regTermTest(fit, ~sm_grp)
  cat(sprintf("Block Wald F(sm_grp): R ddf=%d (python df): F(%d,%d)=%.4f p=%.6f | R default ddf=%d: F=%.4f p=%.6f\n",
              pdf, w1$df, w1$ddf, as.numeric(w1$Ftest), as.numeric(w1$p), w0$ddf, as.numeric(w0$Ftest), as.numeric(w0$p)))
}
