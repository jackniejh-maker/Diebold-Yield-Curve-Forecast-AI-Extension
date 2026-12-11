# Error-property diagnostics

Checks to run on the baseline forecast errors before choosing an error-correction model.

| Diagnostic | Question |
|---|---|
| ACF | Are errors correlated with their own historical values? |
| PACF | Which historical lags contain additional information? |
| Ljung–Box test | Is there statistically detectable autocorrelation? |
| Conditional bias | Does the model systematically overpredict in certain conditions? |
| Heteroskedasticity | Does error variance change with economic conditions? |
| Residual distribution | Are there heavy tails or extreme errors? |
