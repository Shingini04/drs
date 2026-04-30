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
