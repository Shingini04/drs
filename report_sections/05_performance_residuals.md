# 5. Performance of the Ground Motion Model

The final model achieved overall test $R^2=0.874$, MAE = 0.303 log10 units, and RMSE = 0.389 log10 units. This means the model explains most of the variance in log spectral acceleration while retaining an error level consistent with the intrinsic aleatory variability of ground motion. The best period-wise $R^2$ is 0.864 at T10.0000S, while the weakest is 0.454 at T0.0100S. The weak short-period/edge-period response is expected because very short periods are sensitive to instrument processing, high-frequency attenuation, and site-specific kappa effects that are not explicitly included as predictors.

Residual analysis is the key engineering check. A useful GMM should have residuals centered close to zero across magnitude, distance, site stiffness, and period. The combined residual plot shows that median residuals remain close to zero for the main predictor ranges, indicating limited systematic bias. Scatter grows in sparsely populated regions, especially at long distances and in period bands where site/path effects are more complicated. This is physically reasonable: far-field ground motion is controlled by attenuation, scattering, basin response, and event radiation pattern, none of which are fully represented by the current predictor set.

**Table 2. Overall test performance.**

| Metric | Value |
|---|---:|
| Test loss, scaled Huber | 0.156 |
| Test MAE, scaled | 0.447 |
| Overall MAE, log10 | 0.303 |
| Overall RMSE, log10 | 0.389 |
| Overall $R^2$, log10 | 0.874 |

![Figure 7. Predicted versus recorded log10 spectral acceleration.](../ann_outputs/figures/predicted_vs_recorded_log10.png)

![Figure 8. Period-wise performance metrics.](../ann_outputs/figures/metrics_vs_period.png)

![Figure 9. Residual diagnostics versus engineering predictors and period.](../report_outputs/figures/figure_05_residual_diagnostics_combined.png)
## 5.1 Interpretation of Error Magnitudes

A log10 RMSE of 0.389 corresponds to a typical multiplicative scatter of approximately $10^{0.389}$, or about 2.45 times in spectral acceleration. This should be interpreted in the context of earthquake engineering, where even mature empirical GMMs have substantial aleatory variability. The important question is therefore not whether the residuals vanish, but whether they are unbiased, physically explainable, and small enough to support hazard and scenario calculations. The ANN performance is strong because it reaches high global explanatory power while preserving reasonable attenuation and site trends.

Short-period errors are influenced by high-frequency attenuation, local damping, instrument processing, and near-surface kappa effects. Long-period errors are influenced by basin structure, rupture directivity, source duration, and sparse high-quality long-period recordings. Mid-period performance is often strongest because structural response, source radiation, and station recordings are well represented in that band. These period-dependent behaviors are consistent with standard civil-engineering experience: low-rise force demands, mid-rise drift demands, and long-period displacement demands are controlled by different physical mechanisms.

## 5.2 Bias Checks

Residuals versus Mw test whether the model underpredicts large earthquakes or overpredicts small earthquakes. Residuals versus distance test whether attenuation is too steep or too flat. Residuals versus $V_{s30}$ test whether site amplification is biased for soft or stiff sites. Residuals versus period test whether the spectral shape is biased. In the generated diagnostics, the median trends are generally close to zero through the dense parts of the dataset. That is an important result because a high global $R^2$ alone could hide compensating biases: for example, overprediction at short distance and underprediction at long distance. The plotted diagnostics reduce that concern.
