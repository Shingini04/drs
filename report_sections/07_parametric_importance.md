# 7. Parametric Study, Attenuation, and Relative Importance

The parametric plots evaluate whether the ANN behaves like a physically admissible GMM. Magnitude scaling should increase spectral acceleration at all periods, with especially strong long-period increase for large events because rupture dimension, duration, and low-frequency energy grow with Mw. Distance curves should attenuate with $R_{JB}$ due to geometric spreading and material damping. Site-condition curves should show higher long-period response for softer sites and comparatively lower response for stiff-rock conditions, although the exact frequency band depends on the spectral period and the distribution of training data.

The attenuation plots with recorded medians and ANN curves indicate that the model follows the dominant civil-engineering trends. Larger magnitudes produce stronger spectra; increasing distance reduces amplitude; and lower $V_{s30}$ can amplify the spectrum in period bands relevant to flexible buildings and soil deposits. These behaviors support using the model for scenario spectrum generation, preliminary hazard studies, and comparative seismic-demand assessment. However, the model should not be extrapolated blindly beyond the observed magnitude, distance, depth, and site-domain bounds.

Permutation importance identifies the predictors whose disruption most increases global prediction error. The dominant factors are Mag, log_Rjb, Rjb_km, log_Vs30, which is consistent with ground-motion physics: magnitude controls source energy, distance controls path attenuation, and site/depth terms refine spectral shape. The SHAP-style gradient attribution ranks Mag, log_Rjb, Rjb_km, Depth_km as high-sensitivity variables, indicating where the trained network locally changes output most strongly. Because exact SHAP was not available in the local Python environment, the generated attribution figure uses gradient-times-input sensitivity as a technically transparent SHAP-style approximation rather than a formal KernelSHAP/DeepSHAP decomposition.

![Figure 12. Magnitude-scaling parametric response spectra.](../ann_outputs/figures/parametric_magnitude_spectra.png)

![Figure 13. Distance-attenuation parametric response spectra.](../ann_outputs/figures/parametric_rjb_distance_spectra.png)

![Figure 14. Site-condition parametric response spectra for representative scenarios.](../ann_outputs/figures/parametric_vs30_M6p0_R20km.png)

![Figure 15. Attenuation comparison with recorded data.](../ann_outputs/figures/figure_13_rjb_vs_vea_fixed.png)

![Figure 16. Permutation-based relative importance of input parameters.](../report_outputs/figures/figure_06_feature_importance_permutation.png)

![Figure 17. SHAP-style ANN attribution summary.](../report_outputs/figures/figure_07_shap_style_feature_attribution.png)
## 7.1 Engineering Checks on Parametric Behavior

Magnitude scaling should be monotonic for most periods and distances because larger rupture area and seismic moment increase radiated energy. The increase is not uniform with period: long-period ordinates are usually more sensitive to magnitude because large ruptures radiate more low-frequency energy. Distance attenuation should be strongest at high frequencies where scattering and intrinsic attenuation are greater. At long periods the decay may be flatter, particularly in regions with basin-guided waves or efficient propagation paths. The ANN parametric curves should therefore be judged by trend consistency rather than by a single scalar metric.

Site-condition parametric curves are civil-engineering critical. Softer sites can amplify spectral ordinates at periods near the site period, increasing drift and displacement demand in flexible structures. Stiffer sites may have larger high-frequency content relevant to acceleration-sensitive nonstructural components. Because the model uses $V_{s30}$ only, the inferred site response is an average over many soil profiles. For project-specific design, these results should be paired with geotechnical characterization and, where required, one-dimensional or two-dimensional site-response analysis.

## 7.2 Interpretation of Feature Importance

Permutation importance is a global error-based measure: it asks how much prediction performance degrades when a predictor is destroyed. Gradient attribution is a local sensitivity measure: it asks how strongly the output changes around observed input points. The two rankings need not be identical. A feature can be globally important because it structures the data domain, while another can have large local gradients in a smaller region. Agreement between the two methods strengthens confidence that the model is using physically meaningful variables rather than accidental correlations.
