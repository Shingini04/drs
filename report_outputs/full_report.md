# Residual Artificial Neural Network Ground-Motion Model for Earthquake Response Spectra Prediction

**Suggested title:** Residual Artificial Neural Network Ground-Motion Model for Earthquake Response Spectra Prediction

**Abstract.** This project develops and evaluates a compact residual artificial neural network ground-motion model for predicting 5%-damped pseudo-spectral acceleration ordinates from earthquake source, path, and site parameters. The dataset contains 21,196 geometric-mean response-spectrum records from 291 earthquake events and 3,507 stations, with Mw from 4.04 to 9.12, Joyner-Boore distance from 0.00 to 499.96 km, median site stiffness $V_{s30}$ of 380.0 m/s, and hypocentral depth from 3.3 to 365.0 km. The model uses eight engineered predictors and simultaneously outputs 36 log-transformed response-spectrum periods from 0.01 s to 10 s. Event-grouped train, validation, and test partitions were used to reduce leakage from common earthquake sources. The final residual ANN achieved global test $R^2$ = 0.874, MAE = 0.303 log10 units, RMSE = 0.389 log10 units, mean inter-event deviation $\tau$ = 0.300, mean intra-event deviation $\phi$ = 0.315, and mean total deviation $\sigma$ = 0.436. Civil-engineering interpretation shows that the network captures the expected magnitude scaling, distance attenuation, and site-amplification trends needed for seismic hazard and performance-based design workflows. Remaining uncertainty is largest in period bands where sparse long-period observations, basin/path effects, and unmodelled source directivity can dominate the measured spectral ordinates.

**Keywords:** ground-motion model, artificial neural network, response spectra, seismic hazard, residual analysis, site amplification


# 1. Introduction

Ground-motion prediction equations and data-driven ground-motion models are central tools in earthquake engineering because they convert earthquake source, propagation-path, and local-site parameters into intensity measures used for seismic hazard analysis, structural demand estimation, and design-spectrum development. In this project the selected intensity measure is the 5%-damped geometric-mean pseudo-spectral acceleration, $SA(T)$, over 36 periods. This is directly useful for civil engineering because different period ranges correspond to different structural systems: short periods control stiff low-rise buildings and equipment anchorage, intermediate periods control common moment-frame and shear-wall buildings, and long periods control flexible high-rise buildings, bridges, tanks, and base-isolated systems.

The study region represented by the latitude-longitude coverage is dominated by strong offshore and subduction-interface style seismicity, with recording stations distributed across a wide range of distances and site classes. Such regions create a modelling problem that is harder than a simple shallow-crustal dataset because magnitude, depth, source style, path length, and station site condition are not independent. The model must therefore learn nonlinear interactions: large events produce stronger long-period radiation; geometric spreading and anelastic attenuation reduce amplitudes with distance; soft sites amplify longer periods; and deep or interface events can shift spectral content by changing path and source duration.

Traditional ergodic GMMs impose prescribed functional forms for magnitude scaling, attenuation, site response, and aleatory variability. Those equations are interpretable and stable, but they can underfit regional path effects, nonlinear predictor interactions, and period-dependent spectral shape. The ANN model in this project improves the modelling flexibility by learning a multi-output mapping from engineered physical predictors to the complete response spectrum. The novelty is not simply using a neural network; it is using a residual multi-period ANN with event-grouped validation, log-domain spectral targets, explicit path/site transformations, and residual-component evaluation through $\tau$, $\phi$, and $\sigma$.

The practical research gap is that civil-engineering demand models need both predictive accuracy and physically reasonable behavior. A black-box model that gives high $R^2$ but violates attenuation or magnitude scaling is unsafe for engineering use. Therefore, this report evaluates the ANN through performance metrics, residual diagnostics, standard-deviation decomposition, parametric studies, attenuation plots, and feature-importance analysis. The emphasis is on whether the model behaves like a usable ground-motion model rather than only whether it minimizes numerical error.


# 2. Ground Motion Dataset

The dataset contains 21,196 records, 291 earthquake identifiers, and 3,507 station identifiers. Each record includes earthquake metadata, station metadata, source-to-site distance, site stiffness, and spectral ordinates. The principal predictors are moment magnitude Mw, Joyner-Boore distance $R_{JB}$, hypocentral depth, fault-type code, intra/inter flag, and $V_{s30}$. The final model also uses log-transformed versions of distance, site stiffness, and depth. The spectral targets are transformed as $y(T)=\log_{10}(\max(SA(T),10^{-6}))$, which stabilizes variance and makes multiplicative ground-motion error approximately additive.

Filtering removes non-finite values and records with invalid spectral ordinates after clipping. This is necessary because response spectra may contain near-zero values at long periods or numerical underflow at very low amplitudes. The magnitude range is 4.04-9.12 Mw, the mean magnitude is 6.58, $R_{JB}$ extends from 0.00 km to 499.96 km with median 201.31 km, and $V_{s30}$ ranges from 88.2 to 2100.0 m/s with median 380.0 m/s. This broad range is valuable because it exposes the ANN to both near-source and far-field records, as well as soft-to-stiff site conditions.

From a civil-engineering perspective, the dataset is appropriate for spectrum prediction because it includes the variables that govern seismic demand: source energy release, source-to-site path length, near-surface stiffness, and source depth. Its limitations are also important. Sparse cells in the joint magnitude-distance-site space can cause higher uncertainty for large-magnitude near-field records, very soft sites, or long-period spectral ordinates. Such sparsity is visible in the distribution plots and must be considered when applying the model outside the densest data domain.

**Table 1. Dataset summary.**

| Quantity | Value |
|---|---:|
| Records | 21,196 |
| Earthquake IDs | 291 |
| Station IDs | 3,507 |
| Mw range | 4.04 to 9.12 |
| $R_{JB}$ range | 0.00 to 499.96 km |
| $V_{s30}$ range | 88.2 to 2100.0 m/s |
| Depth range | 3.3 to 365.0 km |
| Spectral periods | 36 from 0.01 s to 10 s |

![Figure 1. Spatial distribution of sources and recording stations.](../report_outputs/figures/figure_01_station_event_map.png)

![Figure 2. Statistical distribution of source, path, site, and spectral variables.](../report_outputs/figures/figure_02_dataset_statistics.png)
## 2.1 Civil-Engineering Meaning of the Dataset Variables

Moment magnitude is the primary source-size variable. In structural terms, increasing Mw normally increases not only peak amplitude but also significant duration and long-period content. This matters because two records with similar PGA can produce very different displacement demands in mid-rise and high-rise structures if their spectral shapes differ. Joyner-Boore distance is used as the primary path measure because it is broadly available and physically tied to the closest horizontal distance to the surface projection of the rupture. It does not fully capture rupture geometry, hanging-wall effects, or directivity, but it is a robust first-order attenuation coordinate.

$V_{s30}$ is used as the site-condition proxy because it is the most common variable in engineering ground-motion models and design codes. Lower $V_{s30}$ generally indicates softer soils and larger impedance contrast near the surface, which can amplify shaking at periods related to the soil column's fundamental period. However, $V_{s30}$ alone cannot describe basin depth, nonlinear soil behavior, liquefaction susceptibility, or resonance of layered deposits. This limitation is important when interpreting site-amplification trends in the ANN: the network can learn average site effects, but local geotechnical amplification for a specific project site still requires site-response analysis.

Hypocentral depth affects source-to-site geometry, stress drop proxies, and the frequency content reaching the station. Deeper events can have longer travel paths and different high-frequency attenuation compared with shallow crustal events. The intra/inter flag and fault-type code provide categorical information about source class and event relation. These variables help the model distinguish broad tectonic regimes but do not replace detailed source parameters such as rake, dip, rupture width, hypocentre location on the rupture plane, or rupture velocity.


# 3. Ground Motion Model and Methodology

The ANN represents the ground-motion function

$$\hat{\mathbf y}=f_\theta(\mathbf x),$$

where $\mathbf x=[M_w,R_{JB},\log_{10}(R_{JB}+1),Z_h,F,\log_{10}(V_{s30}),I,\log_{10}(Z_h+1)]$ and $\hat{\mathbf y}$ is a 36-dimensional vector of predicted $\log_{10}SA(T)$ ordinates. The logarithmic distance term expresses the strong nonlinear decay of ground motion with path length, while raw $R_{JB}$ allows the network to retain near-source sensitivity. The logarithmic $V_{s30}$ term follows common site-response practice because stiffness effects are approximately multiplicative in amplitude. Depth is included in raw and logarithmic form to help represent source-depth and path-duration effects.

The target transformation is

$$y_i(T)=\log_{10}\left[\max(SA_i(T),10^{-6})\right].$$

This is standard for GMM development because residuals in linear acceleration units are heteroscedastic: a fixed absolute error has very different engineering meaning at low and high amplitudes. In log space, residuals approximate amplitude ratios, so a residual of 0.30 corresponds to roughly a factor of two. This is directly interpretable for design because code spectra, hazard curves, and fragility functions are usually sensitive to multiplicative uncertainty.

The model was trained using event-grouped splitting, so records from the same earthquake are not simultaneously placed into training and test partitions. This is essential for ground-motion modelling. Random record-level splitting can overstate generalization because the model may see the same event signature during training and testing. Group splitting makes the test result closer to the real engineering task: predicting motions from earthquakes not used to calibrate the model.

Residual components are defined as

$$e_{ij}(T)=y_{ij}(T)-\hat y_{ij}(T),$$

where $i$ denotes event and $j$ denotes station/record within the event. The event term is

$$\eta_i(T)=\frac{1}{n_i}\sum_j e_{ij}(T),$$

and the within-event residual is

$$\epsilon_{ij}(T)=e_{ij}(T)-\eta_i(T).$$

The between-event standard deviation is $\tau(T)=std[\eta_i(T)]$, the within-event standard deviation is $\phi(T)=std[\epsilon_{ij}(T)]$, and the total standard deviation is

$$\sigma(T)=\sqrt{\tau^2(T)+\phi^2(T)}.$$

For civil-engineering use, $\tau$ captures event-to-event source/path variability, $\phi$ captures record-to-record variability after removing the event mean, and $\sigma$ is the aleatory uncertainty used in probabilistic seismic hazard integration.

## 3.1 Network Architecture

The final network is a compact residual multilayer perceptron with 9 hidden neurons as the selected width. The input layer has 8 predictors. Inputs are standardized using a `StandardScaler`, then small Gaussian noise with standard deviation 0.015 is applied during training as regularization. A dense stem with 9 units, batch normalization, and swish activation maps the engineered variables into a learned latent space. One residual MLP block follows, with hidden width 9. The block uses dense layers, batch normalization, swish activation, dropout 0.06, and an additive shortcut. The residual connection improves gradient flow and allows the block to learn corrections to the previous representation rather than relearning the entire mapping.

The output head has a dense 9-unit swish layer, half-strength dropout, and a 36-unit linear output layer named `log10_sa`. PGD is not used as an output; the model predicts only the spectral `T...S` response-period ordinates. Multi-output training is important because response spectra are highly correlated across adjacent periods. Training one period at a time would ignore this smooth spectral dependence and could produce period-to-period irregularities. Joint prediction lets the network learn common source, path, and site features shared across the full spectrum.

![Figure 3. Residual ANN architecture.](../report_outputs/figures/figure_03_network_architecture.png)

![Figure 4. Correlation structure of predictors and representative spectral ordinates.](../report_outputs/figures/figure_04_correlation_heatmap.png)
## 3.2 Predictor Transformations and Physical Justification

The predictor vector intentionally mixes raw and transformed variables. Raw magnitude is retained because empirical magnitude scaling is not purely logarithmic over the full range; small-to-moderate events often scale differently from large events as finite-fault effects become important. Raw distance is included because near-source changes over the first tens of kilometres can be sharp. The $\log_{10}(R_{JB}+1)$ term compresses large distances and gives the network a coordinate closer to conventional attenuation equations, where geometric spreading and anelastic attenuation often appear as logarithmic and approximately linear distance terms. Adding 1 km prevents a singularity at zero distance and keeps near-source records numerically stable.

The response spectrum is predicted in log10 acceleration units. This choice has three advantages. First, ground-motion amplitudes span several orders of magnitude, and log transformation prevents large-amplitude records from dominating the loss. Second, log residuals correspond to multiplicative error, which is how seismic hazard uncertainty is normally represented. Third, period-wise spectra become smoother in log amplitude, making multi-output learning more stable. The model output can be transformed back to physical acceleration using $SA(T)=10^{\hat y(T)}$.

## 3.3 Loss Function and Optimization

The Huber loss with $\delta=0.75$ was selected because earthquake ground-motion datasets contain physically real outliers. Extreme residuals may be caused by rupture directivity, strong site resonance, basin-edge effects, soil nonlinearity, or unmodelled path attenuation. A purely squared-error loss can overfit these extreme records and distort average attenuation behavior. A purely absolute-error loss is robust but can converge more slowly and may underuse moderate residual information. Huber loss behaves quadratically for small residuals and linearly for large residuals, making it a suitable compromise for GMM training.

Batch normalization stabilizes the hidden representations and reduces sensitivity to initial weights. Swish activation is used instead of a hard rectifier because smooth activation is preferable for response-surface modelling: the desired GMM should vary smoothly with Mw, distance, depth, and site stiffness. Dropout and Gaussian noise regularize the model by preventing brittle dependence on individual standardized predictors. L2 regularisation and optimizer weight decay further constrain the effective complexity of the network. Gradient clipping limits unstable updates, which is useful when multi-output spectra contain high-variance period bands.

## 3.4 Why a Multi-Output Residual ANN is Appropriate

A response spectrum is not a collection of independent scalar outputs. Adjacent periods are correlated because they are derived from the same acceleration time history and controlled by the same earthquake source and path. A multi-output ANN exploits this correlation by sharing hidden layers across all periods. This shared representation acts as a data-driven spectral-shape model. It also reduces computational cost because one forward pass gives the complete spectrum.

Residual blocks are especially useful because the mapping from predictors to response spectra has both simple and complex parts. Some trends, such as stronger motion for larger Mw and lower motion at larger distance, are smooth first-order effects. Other trends, such as period-dependent site amplification and magnitude-distance interaction, are higher-order corrections. Residual connections let deeper layers learn these corrections while preserving the lower-order representation. In engineering language, the architecture learns a baseline attenuation model plus nonlinear adjustments.

## 3.5 Validation Philosophy

The validation strategy is designed around engineering generalization, not merely statistical convenience. Grouping by earthquake ID prevents the model from learning an event-specific offset during training and then being credited for predicting other records from the same event during testing. This is analogous to evaluating whether a GMM can predict a future earthquake rather than interpolate within an earthquake it already knows. The residual decomposition then checks whether event terms remain significant. A small mean residual but large $\tau$ would indicate that the model is unbiased on average but still misses event-level source/path effects.


# 4. Hyperparameter Tuning

Hyperparameter tuning examined batch size, learning rate, dropout, and hidden-layer width. The recorded sensitivity experiments show that validation error changes nonlinearly with optimizer step size and model capacity. The best validation-MSE row in the saved tuning table used batch size 256, learning rate 1.0e-03, dropout 0.05, and 128 neurons in the compact sensitivity model, with validation MSE 0.2887. The final production model was trained with 9 hidden neurons, learning rate $7\times10^{-4}$, dropout 0.06, L2 regularisation $3\times10^{-4}$, weight decay $10^{-5}$, batch size 1024, Huber loss, gradient clipping, early stopping, and cosine warm-up scheduling.

The tuning criterion was not only minimum validation loss. For a GMM, the selected model must also produce physically reasonable attenuation and spectral-shape behavior. Excessively large models can reduce training error while generating unstable period-to-period response spectra or unrealistic far-field decay. Too small a model underfits nonlinear site and magnitude interactions. The chosen residual ANN is therefore a bias-variance compromise: sufficient capacity to learn nonlinear ground-motion scaling, but regularized enough to preserve smooth engineering trends.

![Figure 5. Training history of final ANN model.](../ann_outputs/training_curves.png)

![Figure 6. Hyperparameter sensitivity summary.](../ann_outputs/figures/hyperparameter_sensitivity_combined.png)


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


# 6. Standard Deviation Components

The standard-deviation decomposition gives mean $\tau=0.300$, mean $\phi=0.315$, and mean $\sigma=0.436$. The total standard deviation ranges from 0.171 to 0.515 log10 units across period. In engineering terms, $\tau$ is the component that shifts all records from the same earthquake up or down and therefore strongly affects hazard at low annual exceedance probabilities. $\phi$ represents station-to-station and record-to-record scatter within the same event, including local site response, path heterogeneity, directivity, and measurement variability.

The period dependence of $\tau$, $\phi$, and $\sigma$ is important. Short-period residuals are influenced by high-frequency attenuation and local shallow stiffness. Intermediate periods are usually better constrained because many structures and records have strong signal content there. Long periods can have higher uncertainty because fewer records contain strong long-period energy and because basin and rupture-directivity effects become more prominent. The ANN reduces but cannot eliminate these components because the dataset does not include explicit basin depth, rupture distance, hanging-wall geometry, directivity parameters, or path-specific quality factor.

![Figure 10. Between-event, within-event, and total standard deviation versus period.](../ann_outputs/figures/tau_phi_sigma_vs_period.png)

![Figure 11. Predicted response spectra for representative source-site scenarios.](../ann_outputs/figures/predicted_response_spectra.png)
## 6.1 Use of Standard Deviation in Hazard and Design

In probabilistic seismic hazard analysis, standard deviation has a large effect on hazard at low probabilities of exceedance. A model with the same median prediction but larger $\sigma$ can produce higher design-level motions because the upper tail contributes strongly to rare-event hazard. Therefore, reporting only median spectra is incomplete. The $\tau$-$\phi$-$\sigma$ decomposition helps engineers and hazard analysts understand whether uncertainty is dominated by event-to-event variability or within-event record variability.

If $\tau$ is high, epistemic improvements should target source and path descriptors: stress drop, rupture dimensions, event class, regional attenuation, and directivity. If $\phi$ is high, improvements should target station/path/site descriptors: basin depth, site period, nonlinear soil response, three-dimensional path effects, and station-specific residual terms. In this project, both components remain meaningful, which indicates that future nonergodic modelling would be useful. A station-specific or path-specific term could reduce repeatable residuals and improve site-specific seismic design spectra.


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
