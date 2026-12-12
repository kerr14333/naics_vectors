# Lesson 5, optional R part. Run from the repo folder after 05.py:
#   Rscript course/solutions/05.R
K <- as.matrix(read.csv("course/workbench/K_hier.csv", row.names = 1, check.names = FALSE))
d <- read.csv("course/workbench/sim.csv", colClasses = c(code = "character"))
tau <- 0.5; sigma <- 1
seen <- d$n > 0
A <- tau^2 * K[seen, seen] + diag(sigma^2 / d$n[seen])
alpha_hat <- tau^2 * K[, seen] %*% solve(A, d$ybar[seen])
cat("RMSE, kernel with hier K:", round(sqrt(mean((alpha_hat - d$alpha)^2)), 3), "\n")
