# Does the Berkeley admissions data show bias against women? Simpson's paradox, tested

Pooled admission rates, department-level odds ratios, a Mantel-Haenszel common odds ratio, direct standardisation and a bootstrap, on the 1973 UC Berkeley graduate admissions counts.

**Data.** Applications to the six largest graduate departments at UC Berkeley in autumn 1973, by department, sex and outcome (4,526 applicants), from Bickel, Hammel and O'Connell, Science 187 (1975). The counts ship with R as `UCBAdmissions`; the notebook downloads the table from the Rdatasets mirror at https://vincentarelbundock.github.io/Rdatasets/csv/datasets/UCBAdmissions.csv into `data/`.

**Question.** Pooled over departments, men were admitted more often than women. Does that survive once department is held fixed?

**Results.**

| Estimate | Value | 95% interval |
|---|---|---|
| Admission rate, men / women (pooled) | 44.5% / 30.4% | |
| Pooled odds ratio, men vs women | 1.84 | 1.63 to 2.09 (bootstrap) |
| Mantel-Haenszel odds ratio across departments | 0.90 | 0.78 to 1.06 (bootstrap) |
| Standardised rate gap, men minus women | -0.043 | -0.076 to -0.004 (bootstrap) |

Standardised to the same department mix, women were admitted at 43.0% and men at 38.7%. The Cochran-Mantel-Haenszel test does not reject a common odds ratio of 1 (chi-square 1.43, p = 0.23). The Breslow-Day (Tarone) test rejects homogeneity of the department odds ratios (chi-square 18.8, 5 df, p = 0.002), driven by department A, where women were admitted more often (OR 0.35). Across departments, the admission rate and the share of women among applicants correlate at r = -0.79 (n = 6).

**Caveats.** One year and six departments, sex recorded as binary, published counts only (no applicant-level covariates). Some cells are small (25 women applied to department B). Holding department fixed does not rule out bias earlier in the pipeline, such as who applies or how departments recruit. Dropping one department at a time moves the Mantel-Haenszel odds ratio between 0.82 and 1.03.

**Files.** `berkeley_simpson.ipynb` (analysis with outputs and equations), `build.py` (builds the notebook), `cards.py` and `cards/` (summary images), `figures/`, CSV outputs.

Run: `pip install pandas numpy scipy matplotlib nbconvert`, then `python build.py` and execute the notebook.
