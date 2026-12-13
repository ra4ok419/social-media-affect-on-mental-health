# PRIMARY source of the main-result intervals (R `survey`); statsmodels values are only a check.
# Run from any directory: Rscript src/r_primary/primary_intervals.R
# Inputs : outputs/data/yrbs_2023_2025.csv, outputs/r_primary/race_sexid.csv (python src/r_primary/export_race_sexid.py)
# Outputs: outputs/r_primary/{coefs,blocks,contrasts,standardized,shares_fig01}.csv
#
# Design: per wave svydesign(ids=~PSU, strata=~STRATUM, weights=~WEIGHT, nest=TRUE) on the WHOLE wave;
# every model / share is a domain (subset()) of it, Taylor linearisation.
# df: primary = degf(domain design) = #PSU - #strata with rows in the domain (= Python's G - H);
#     sensitivity = svyglm df.residual = degf - (#coef - 1), the default of confint/regTermTest/summary.
# Standardised prevalences (predicted marginals): exposure set for every model row, weighted mean of predictions.
#   'lin'  : influence psi_i = w_i (mu_i - theta)/W + h_i' grad, with h = svyglm's beta influence (estfun %*% Ainv);
#            variance = svyrecvar(psi) (stratum-centred PSU totals) -> includes covariate-mean uncertainty (primary);
#   'delta': grad' vcov(svyglm) grad (covariate distribution fixed).
suppressPackageStartupMessages(library(survey))
.file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
ROOT <- if (length(.file_arg)) normalizePath(file.path(dirname(.file_arg[1]), "..", "..")) else getwd()
OUT <- file.path(ROOT, "outputs", "r_primary")
# No stratum of either full wave has a single PSU (asserted below), so this option never changes a number;
# kept identical to src/r_check/*.R. Domains use survey's default survey.adjust.domain.lonely = FALSE.
options(survey.lonely.psu = "adjust", width = 160)
cat(sprintf("R %s | survey %s | lonely.psu = '%s'\n", R.version.string, as.character(packageVersion("survey")),
            getOption("survey.lonely.psu")))

raw <- read.csv(file.path(ROOT, "outputs/data/yrbs_2023_2025.csv"), stringsAsFactors = FALSE)
rs <- read.csv(file.path(ROOT, "outputs/r_primary/race_sexid.csv"), stringsAsFactors = FALSE, na.strings = "")
stopifnot(nrow(raw) == 30813L, nrow(rs) == nrow(raw), all(rs$year == raw$year))
raw$race <- rs$race; raw$sexid <- rs$sexid
raw$pmh_high <- ifelse(is.na(raw$poor_mental_health), NA, as.numeric(raw$poor_mental_health >= 4))
s <- raw$social_media
raw$sm_grp <- factor(ifelse(is.na(s), NA, ifelse(s == 1, "1", ifelse(s <= 5, "2-5", as.character(s)))),
                     levels = c("1", "2-5", "6", "7", "8"))
raw$sm_hi <- ifelse(is.na(s), NA, as.numeric(s >= 6))
raw$sex_f <- ifelse(is.na(raw$sex), NA, as.numeric(raw$sex == 1))
raw$active_d <- raw$active_days - 1
raw$sleep_f <- factor(as.character(raw$sleep), levels = c("5", "1", "2", "3", "4", "6", "7"))
raw$grade_f <- factor(as.character(raw$grade), levels = as.character(1:5))
raw$race_f <- factor(raw$race, levels = c("White", "AI/AN", "Asian", "Black", "Hispanic", "Other/multiple"))
raw$sexid_f <- factor(raw$sexid, levels = c("Heterosexual", "Bisexual", "Gay/lesbian", "Other/unsure"))
stopifnot(sum(!is.na(raw$race)) == sum(!is.na(raw$race_f)), sum(!is.na(raw$sexid)) == sum(!is.na(raw$sexid_f)))

# R term -> statsmodels term (consumers join on it)
py_term <- function(nm) {
  one <- function(x) {
    parts <- strsplit(x, ":", fixed = TRUE)[[1]]
    paste(vapply(parts, function(p) {
      if (p == "(Intercept)") return("Intercept")
      for (pre in list(c("sm_grp", "C(sm_grp, Treatment('1'))[T.%s]", ""), c("sleep_f", "C(sleep, Treatment(5.0))[T.%s.0]", ""),
                       c("grade_f", "C(grade, Treatment(1.0))[T.%s.0]", ""), c("race_f", "C(race, Treatment('White'))[T.%s]", ""),
                       c("sexid_f", "C(sexid, Treatment('Heterosexual'))[T.%s]", "")))
        if (startsWith(p, pre[1])) return(sprintf(pre[2], substring(p, nchar(pre[1]) + 1)))
      p
    }, ""), collapse = ":")
  }
  vapply(nm, one, "")
}

COV <- list(
  project = c("sex_f", "sleep_f", "cyberbullied", "grade_f", "active_d"),
  demo = c("sex_f", "grade_f", "race_f", "sexid_f"),
  ext = c("sex_f", "grade_f", "race_f", "sexid_f", "sleep_f", "cyberbullied", "active_d"))
ALL_COV <- union(COV$demo, COV$ext)
coefs <- list(); blocks <- list(); stds <- list(); cons <- list(); shares <- list()
tq <- function(df) qt(0.975, df)

std_contrast <- function(fit, des, var, v0, v1) {
  # subset() keeps only domain rows, but fpc$sampsize keeps each stratum's full PSU count, so svyrecvar
  # centres PSU totals as a domain analysis of the whole wave (out-of-domain PSUs count as zero totals).
  d <- des$variables; w <- 1 / des$prob; W <- sum(w)
  stopifnot(length(fit$na.action) == 0, nrow(model.matrix(fit)) == nrow(d))
  # beta influence exactly as survey:::svy.varcoef builds it
  h <- (model.matrix(fit) * as.vector(resid(fit, "working")) * fit$weights) %*% fit$naive.cov  # Ainv: the model-based (bread) matrix svyglm keeps
  V <- vcov(fit)
  Vh <- svyrecvar(h, des$cluster, des$strata, des$fpc, postStrata = des$postStrata)
  stopifnot(max(abs(Vh - V)) < 1e-10 * max(abs(V)))  # self-check: reproduces svyglm's own vcov
  tt <- delete.response(terms(fit)); beta <- coef(fit)
  mm <- function(nd) model.matrix(tt, model.frame(tt, nd, xlev = fit$xlevels))
  # self-check: weighted mean prediction at observed values == weighted outcome mean (score equation)
  stopifnot(abs(sum(w * plogis(mm(d) %*% beta)) / W - sum(w * d[[all.vars(formula(fit))[1]]]) / W) < 1e-8)
  piece <- function(val) {
    nd <- d
    nd[[var]] <- if (is.factor(d[[var]])) factor(rep(val, nrow(d)), levels = levels(d[[var]])) else val
    X <- mm(nd); mu <- as.vector(plogis(X %*% beta))
    theta <- sum(w * mu) / W
    grad <- colSums(w * mu * (1 - mu) * X) / W
    list(theta = theta, grad = grad, psi = w * (mu - theta) / W + as.vector(h %*% grad))
  }
  a <- piece(v0); b <- piece(v1)
  est <- c(rd = b$theta - a$theta, lpr = log(b$theta / a$theta))
  g <- rbind(rd = b$grad - a$grad, lpr = b$grad / b$theta - a$grad / a$theta)
  psi <- cbind(rd = b$psi - a$psi, lpr = b$psi / b$theta - a$psi / a$theta)
  se_lin <- sqrt(diag(svyrecvar(psi, des$cluster, des$strata, des$fpc, postStrata = des$postStrata)))
  se_del <- sqrt(diag(g %*% V %*% t(g)))
  list(P0 = a$theta, P1 = b$theta, est = est, se_lin = se_lin, se_del = se_del)
}

fit_model <- function(d, des_wave, wave, outcome, covs, expo, model, rows = NULL, std = list()) {
  rhs <- switch(expo, sm = c("sm_grp", covs), hi = c("sm_hi", covs), smxsex = c("sm_grp*sex_f", setdiff(covs, "sex_f")))
  vars <- unique(c(outcome, if (expo == "hi") "sm_hi" else "sm_grp", covs))
  cc <- complete.cases(d[, vars]) & (if (is.null(rows)) TRUE else rows)
  des <- subset(des_wave, cc)
  fit <- svyglm(as.formula(paste(outcome, "~", paste(rhs, collapse = " + "))), design = des, family = quasibinomial())
  n <- sum(cc); stopifnot(nobs(fit) == n)
  G <- length(unique(paste(d$STRATUM, d$PSU)[cc])); H <- length(unique(d$STRATUM[cc]))
  dfp <- degf(des); dfr <- fit$df.residual
  stopifnot(dfp == G - H)
  key <- data.frame(wave = wave, outcome = outcome, model = model, n = n, df_primary = dfp, df_resid = dfr)
  co <- coef(summary(fit)); b <- co[, 1]; se <- co[, 2]
  coefs[[length(coefs) + 1]] <<- cbind(key, term_r = rownames(co), term = py_term(rownames(co)), coef = b, se = se,
    OR = exp(b), lo = exp(b - tq(dfp) * se), hi = exp(b + tq(dfp) * se), p = 2 * pt(-abs(b / se), dfp),
    lo_resid = exp(b - tq(dfr) * se), hi_resid = exp(b + tq(dfr) * se), p_resid = 2 * pt(-abs(b / se), dfr), row.names = NULL)
  tl <- attr(terms(fit), "term.labels")
  for (bl in tl) {
    w1 <- regTermTest(fit, as.formula(paste("~", bl)), df = dfp); w0 <- regTermTest(fit, as.formula(paste("~", bl)))
    stopifnot(w0$ddf == dfr)
    blocks[[length(blocks) + 1]] <<- cbind(key, block = sub("_f$", "", sub("sm_grp:sex_f", "sm_grp:sex", bl)),
      F = as.numeric(w1$Ftest), ndf = w1$df, p = as.numeric(w1$p), p_resid = as.numeric(w0$p))
  }
  for (nm in names(std)) {
    sp <- std[[nm]]; r <- std_contrast(fit, des, sp[[1]], sp[[2]], sp[[3]])
    for (k in c("rd", "lpr")) {
      tr <- function(x) if (k == "lpr") exp(x) else 100 * x
      e <- r$est[[k]]
      row <- data.frame(contrast = nm, measure = if (k == "lpr") "PR" else "RD", P0 = 100 * r$P0, P1 = 100 * r$P1,
                        est = tr(e), se_lin = r$se_lin[[k]], se_delta = r$se_del[[k]])
      for (v in c("lin", "delta")) for (dd in c("primary", "resid")) {
        se_ <- if (v == "lin") r$se_lin[[k]] else r$se_del[[k]]; df_ <- if (dd == "primary") dfp else dfr
        sfx <- paste0("_", v, if (dd == "resid") "_resid" else "")
        row[[paste0("lo", sfx)]] <- tr(e - tq(df_) * se_); row[[paste0("hi", sfx)]] <- tr(e + tq(df_) * se_)
        row[[paste0("p", sfx)]] <- 2 * pt(-abs(e / se_), df_)
      }
      stds[[length(stds) + 1]] <<- cbind(key, row)
    }
  }
  fit
}

add_contrast <- function(fit, key, label, w) {
  sc <- svycontrast(fit, w); e <- as.numeric(coef(sc)); se <- as.numeric(SE(sc))
  r <- key; r$contrast <- label; r$ratio <- exp(e); r$se <- se
  for (dd in c("primary", "resid")) { df_ <- if (dd == "primary") key$df_primary else key$df_resid
    sfx <- if (dd == "resid") "_resid" else ""
    r[[paste0("lo", sfx)]] <- exp(e - tq(df_) * se); r[[paste0("hi", sfx)]] <- exp(e + tq(df_) * se)
    r[[paste0("p", sfx)]] <- 2 * pt(-abs(e / se), df_) }
  cons[[length(cons) + 1]] <<- r
}

STD_FULL <- list(sm8v1 = list("sm_grp", "1", "8"), cyber = list("cyberbullied", 0, 1), sleep4v8 = list("sleep_f", "5", "1"))
for (wave in c(2023, 2025)) {
  d <- raw[raw$year == wave, , drop = FALSE]
  stopifnot(!anyNA(d[, c("PSU", "STRATUM", "WEIGHT")]))
  npsu <- tapply(d$PSU, d$STRATUM, function(x) length(unique(x)))
  stopifnot(all(npsu >= 2))  # no lonely PSU in the full-wave design
  des_wave <- svydesign(ids = ~PSU, strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE, data = d)
  cat(sprintf("\n[%d] n=%d strata=%d PSU=%d degf(full wave)=%d\n", wave, nrow(d), length(npsu), sum(npsu), degf(des_wave)))
  for (out in c("sad_hopeless", "pmh_high")) {
    f <- fit_model(d, des_wave, wave, out, COV$project, "sm", "full", std = STD_FULL)
    k <- tail(coefs, 1)[[1]][1, 1:6]
    add_contrast(f, k, "cyber_minus_sm8", c(cyberbullied = 1, sm_grp8 = -1))
    add_contrast(f, k, "sleep4_minus_sm8", c(sleep_f1 = 1, sm_grp8 = -1))
    fit_model(d, des_wave, wave, out, COV$project, "hi", "cdc", std = list(hi = list("sm_hi", 0, 1)))
    fit_model(d, des_wave, wave, out, COV$project, "smxsex", "interact")
  }
  for (out in c("sad_hopeless", "pmh_high", "considered_suicide")) {
    common <- complete.cases(d[, c(out, "sm_grp", ALL_COV)])
    for (st in c("own", "project", "demo", "ext")) {
      covs <- if (st == "own") COV$project else COV[[st]]
      rows <- if (st == "own") NULL else common
      fit_model(d, des_wave, wave, out, covs, "sm", paste0("set_", st), rows, std = list(sm8v1 = STD_FULL$sm8v1))
      fit_model(d, des_wave, wave, out, covs, "hi", paste0("set_", st, "_hi"), rows, std = list(hi = list("sm_hi", 0, 1)))
    }
  }
  # (f) weighted outcome shares by 8 social-media levels; Korn-Graubard ("beta") CIs, df = degf(domain)
  for (out in c("sad_hopeless", "pmh_high")) for (lv in 1:8) {
    dom <- subset(des_wave, !is.na(social_media) & social_media == lv & !is.na(d[[out]]))
    ci <- svyciprop(as.formula(paste0("~I(", out, " == 1)")), dom, method = "beta")
    yy <- d[[out]][!is.na(d$social_media) & d$social_media == lv & !is.na(d[[out]])]
    shares[[length(shares) + 1]] <- data.frame(wave = wave, outcome = out, level = lv, n = length(yy),
      pct = 100 * as.numeric(ci), lo = 100 * attr(ci, "ci")[1], hi = 100 * attr(ci, "ci")[2],
      se = 100 * as.numeric(SE(svymean(as.formula(paste0("~", out)), dom))), df = degf(dom),
      pct_unweighted = 100 * mean(yy), method = "svyciprop beta (Korn-Graubard)")
  }
}

wr <- function(x, f) { x <- do.call(rbind, x); write.csv(x, file.path(OUT, f), row.names = FALSE); cat(sprintf("wrote outputs/r_primary/%s (%d rows)\n", f, nrow(x))); x }
co <- wr(coefs, "coefs.csv"); bl <- wr(blocks, "blocks.csv"); st <- wr(stds, "standardized.csv")
cn <- wr(cons, "contrasts.csv"); sh <- wr(shares, "shares_fig01.csv")

pr <- function(x) cat(sprintf("%s %s %s: %s\n", x$wave, x$outcome, x$model, x$txt), sep = "")
cat("\nKey results (primary df = degf(domain) = G - H; t-based):\n")
k <- co[co$model == "full" & co$term_r == "sm_grp8", ]
k$txt <- sprintf("OR 8v1 %.2f [%.2f, %.2f] p=%.4f | df.residual: [%.2f, %.2f] p=%.4f (df %d / %d)", k$OR, k$lo, k$hi, k$p,
                 k$lo_resid, k$hi_resid, k$p_resid, k$df_primary, k$df_resid); pr(k)
k <- bl[bl$model == "full" & bl$block == "sm_grp", ]
k$txt <- sprintf("block sm_grp F(%d,%d)=%.2f p=%.4f | p(df.residual)=%.4f", k$ndf, k$df_primary, k$F, k$p, k$p_resid); pr(k)
k <- st[st$model %in% c("full", "cdc") & st$contrast %in% c("sm8v1", "hi"), ]
k$txt <- sprintf("%s %s P0=%.2f P1=%.2f %.2f [%.2f, %.2f] (lin) delta [%.2f, %.2f]", k$contrast, k$measure, k$P0, k$P1, k$est,
                 k$lo_lin, k$hi_lin, k$lo_delta, k$hi_delta); pr(k)
