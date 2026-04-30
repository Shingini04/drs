# 6. Standard Deviation Components

The standard-deviation decomposition gives mean $\tau=0.300$, mean $\phi=0.315$, and mean $\sigma=0.436$. The total standard deviation ranges from 0.171 to 0.515 log10 units across period. In engineering terms, $\tau$ is the component that shifts all records from the same earthquake up or down and therefore strongly affects hazard at low annual exceedance probabilities. $\phi$ represents station-to-station and record-to-record scatter within the same event, including local site response, path heterogeneity, directivity, and measurement variability.

The period dependence of $\tau$, $\phi$, and $\sigma$ is important. Short-period residuals are influenced by high-frequency attenuation and local shallow stiffness. Intermediate periods are usually better constrained because many structures and records have strong signal content there. Long periods can have higher uncertainty because fewer records contain strong long-period energy and because basin and rupture-directivity effects become more prominent. The ANN reduces but cannot eliminate these components because the dataset does not include explicit basin depth, rupture distance, hanging-wall geometry, directivity parameters, or path-specific quality factor.

![Figure 10. Between-event, within-event, and total standard deviation versus period.](../ann_outputs/figures/tau_phi_sigma_vs_period.png)

![Figure 11. Predicted response spectra for representative source-site scenarios.](../ann_outputs/figures/predicted_response_spectra.png)
## 6.1 Use of Standard Deviation in Hazard and Design

In probabilistic seismic hazard analysis, standard deviation has a large effect on hazard at low probabilities of exceedance. A model with the same median prediction but larger $\sigma$ can produce higher design-level motions because the upper tail contributes strongly to rare-event hazard. Therefore, reporting only median spectra is incomplete. The $\tau$-$\phi$-$\sigma$ decomposition helps engineers and hazard analysts understand whether uncertainty is dominated by event-to-event variability or within-event record variability.

If $\tau$ is high, epistemic improvements should target source and path descriptors: stress drop, rupture dimensions, event class, regional attenuation, and directivity. If $\phi$ is high, improvements should target station/path/site descriptors: basin depth, site period, nonlinear soil response, three-dimensional path effects, and station-specific residual terms. In this project, both components remain meaningful, which indicates that future nonergodic modelling would be useful. A station-specific or path-specific term could reduce repeatable residuals and improve site-specific seismic design spectra.
