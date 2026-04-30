# 8. Discussion, Conclusions, Limitations, and Future Scope

The project demonstrates that a residual ANN can function as a technically defensible ground-motion model when it is trained with event-grouped splits, evaluated in the log spectral domain, and checked through residual and parametric behavior. The overall $R^2$ of 0.874 is strong for earthquake ground motion, where irreducible variability is large. The model captures magnitude scaling, attenuation with distance, and site-condition effects while predicting the full response spectrum in a single pass. This is valuable for civil engineers because it can generate design-relevant spectra for scenario earthquakes without fitting independent equations at each period.

The main engineering inference is that the model is most reliable inside the dense data domain and for comparative scenario studies. Its predictions are suitable for interpreting trends in spectral demand, ranking source-site scenarios, and supporting hazard-model development. For code-level design, the predictions should be combined with standard hazard practice, epistemic uncertainty, and regional validation. The residual standard deviations remain significant, as expected for ground motion, so deterministic ANN predictions should not be interpreted as exact motions.

Limitations include uneven station distribution, potential regional bias, sparse large-magnitude near-source records, lack of explicit basin-depth and directivity predictors, categorical simplification of fault mechanism, and limited representation of nonergodic station/path terms. The model also uses $V_{s30}$ as the primary site proxy, but civil-engineering site response depends on full velocity profile, soil nonlinearity, depth to impedance contrast, basin geometry, and strain-compatible damping.

Future work should add regionalized path terms, station-specific nonergodic effects, basin-depth parameters such as $Z_{1.0}$ or $Z_{2.5}$, rupture-distance alternatives, directivity indicators, and physics-based synthetic records for sparse source-site cells. Exact SHAP or integrated-gradient explainability can be added if the required packages are available. A final production GMM should also include epistemic model branches, external validation against independent records, and hazard-curve testing to verify its effect on design spectra.

# References

Abrahamson, N. A., Silva, W. J., and Kamai, R. (2014). Summary of the ASK14 ground motion relation for active crustal regions. *Earthquake Spectra*, 30(3), 1025-1055.

Boore, D. M., Stewart, J. P., Seyhan, E., and Atkinson, G. M. (2014). NGA-West2 equations for predicting PGA, PGV, and 5%-damped PSA for shallow crustal earthquakes. *Earthquake Spectra*, 30(3), 1057-1085.

Campbell, K. W., and Bozorgnia, Y. (2014). NGA-West2 ground motion model for the average horizontal components of PGA, PGV, and 5%-damped linear acceleration response spectra. *Earthquake Spectra*, 30(3), 1087-1115.

Chiou, B. S.-J., and Youngs, R. R. (2014). Update of the Chiou and Youngs NGA model for the average horizontal component of peak ground motion and response spectra. *Earthquake Spectra*, 30(3), 1117-1153.

Seyhan, E., and Stewart, J. P. (2014). Semi-empirical nonlinear site amplification from NGA-West2 data and simulations. *Earthquake Spectra*, 30(3), 1241-1256.

Stafford, P. J. (2014). Crossed and nested mixed-effects approaches for enhanced model development and removal of the ergodic assumption in empirical ground-motion models. *Bulletin of the Seismological Society of America*, 104(2), 702-719.
## 8.1 Practical Civil-Engineering Use

The trained ANN can be used to generate response spectra for scenario earthquakes by specifying magnitude, distance, depth, source class, site stiffness, and event flag. Such spectra can support preliminary seismic demand studies, bridge and building vulnerability screening, comparison of soil classes, and sensitivity studies for performance-based earthquake engineering. The output is especially useful when many scenario spectra are needed quickly because the model predicts all periods simultaneously.

For formal design, the model should be used with care. Building-code spectra include conservatism, hazard-targeting, site coefficients, and risk objectives that are not identical to median recorded ground motions. A data-driven GMM should therefore inform design rather than replace code procedures unless it has been fully incorporated into a regional probabilistic seismic hazard model. The correct engineering workflow is to combine median predictions, aleatory variability, epistemic model uncertainty, and site-specific geotechnical effects.

## 8.2 Final Conclusions

The final conclusion is that the residual ANN is technically credible as a research ground-motion model. It achieves strong predictive performance, uses physically interpretable predictors, respects the lognormal character of ground-motion variability, and passes the main civil-engineering sanity checks through residual, attenuation, parametric, and importance analyses. The model is not a complete replacement for regional GMM development, but it is a strong machine-learning foundation for nonergodic and site-aware seismic-demand modelling.
