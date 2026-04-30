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
