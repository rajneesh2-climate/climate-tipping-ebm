# Rate, Magnitude and Duration of Forcing in a Nonlinear Energy Balance Model

Reproduction and extension of the energy balance tipping experiments of Ashwin, Wieczorek, Vitolo and Cox (2012), benchmarked against NASA CERES EBAF Ed4.2.1 and HadCRUT5 5.2.0.0 observations.

**Research question:** In a zero-dimensional energy balance model with ice–albedo feedback, how do the magnitude, rate and duration of a forcing change decide whether the climate state tips, and how realistic is the model's present-day state?

## Key results

- **Reproduction:** all four panels of Ashwin et al. (2012), Fig. 7, reproduced. The critical rate is 0.176 per year against the paper's 0.185 (5% lower). Because r_c × C is exactly constant, the gap equals a 5% difference in the model's timescale (C = 9.5 × 10⁷ J m⁻² K⁻¹ would give 0.185); the paper gives c = 10⁸ and does not state its year length, so the cause is not identified. Figure 6 therefore shows rates of 0.17 and 0.19 per year (paper: 0.18 and 0.19).
- **Rate:** the same parameter shift tips when ramped over 10 or 20 years but recovers over 40 years (critical ramp duration 30.7 years).
- **Overshoot:** a threshold can be crossed briefly without tipping. The tip/no-tip boundary follows A·t_e² = 16/d_b (Ritchie, Karabacak & Sieber, 2019) to within 0.13% over a 250-fold range of overshoot amplitude.
- **Observations:** the model matches present-day temperature (within 1.3%) and emissivity (within 0.4%), but its climate sensitivity (13.5 K) is 4.5 times the IPCC AR6 best estimate (3 K), and its albedo sensitivity is 2.4 times the observed year-to-year value.
- **Sensitivity:** the published parameters lie within 0.13% of the tipping point; with the CERES-measured solar input the warm state disappears. The model is a tool for understanding tipping mechanisms, not for predicting Earth's thresholds.

## Repository structure

```
data/raw/             original data files and SOURCES.txt
data/processed/       cleaned annual data
src/constants.py      all parameters (Ashwin et al. 2012, Table 1)
src/model.py          model equations and equilibria
src/01_...08_*.py     data processing and experiments E1-E7
tests/                verification tests V1-V7
results/figures/      Figures 1-11
results/numerical_results/   numbers from every experiment
```

## How to reproduce

Requires Python 3.12 or newer.

```
python3 -m venv climate-env
source climate-env/bin/activate
pip install -r requirements.txt
cd src
python 01_process_data.py      # HadCRUT5, Figure 1
python 01b_process_ceres.py    # CERES, Figures 2-3
python 02_equilibria.py        # E2 equilibria and bifurcation, Figures 4-5
python 03_reproduce_fig7.py    # E1 reproduction, Figure 6
python 04_rate.py              # E3 rate, Figure 7
python 05_overshoot.py         # E4 overshoot, Figure 8
python 06_magnitude.py         # E5 forcing magnitude, Figure 9
python 07_benchmark.py         # E6 observational benchmark, Figure 10
python 08_sensitivity.py       # E7 parameter sensitivity, Figure 11
cd ..
python -m pytest -v tests/     # verification V1-V7
```

## Model

c dT/dt = ¼ m I₀ [1 − (a₂ − b₂T²)] − e_SA σ T⁴ + F(t)

Zero-dimensional energy balance model of Fraedrich (1978) as used by Ashwin et al. (2012), with their Table 1 parameters: I₀ = 1366 W m⁻², e_SA = 0.62, a₂ = 1.6927, b₂ = 1.690 × 10⁻⁵ K⁻², c = 10⁸ J m⁻² K⁻¹ (a 30 m ocean layer). F(t) is an external forcing added for the experiments.

## Data

| Dataset | Version | File | Source |
| --- | --- | --- | --- |
| HadCRUT5 global annual mean | 5.2.0.0 | `data/raw/HadCRUT.5.2.0.0.analysis.summary_series.global.annual.csv` | Met Office Hadley Centre and CRU (Morice et al., 2021) |
| CERES EBAF-TOA global monthly means | Ed4.2.1 | `data/raw/ceres_ebaf_toa_ed4.2.1_global_monthly.csv` | NASA Langley, doi:10.5067/TERRA-AQUA-NOAA20/CERES/EBAF-TOA_L3B004.2.1 |

The CERES file is an exact text copy (4 decimal places) of the variables gsolar_mon, gtoa_sw_all_mon, gtoa_lw_all_mon and gtoa_net_all_mon from the downloaded NetCDF subset (March 2000 to December 2025). Absolute temperatures use a 1961–1990 global mean of 14.0 °C (Jones et al., 1999).

## Verification

All seven tests pass: V1 equilibria (three methods agree), V2 linear stability, V3 solver convergence, V4 scaling law r_c × C, V5 energy conservation, V6 noise time step, V7 reproduction (critical rate within 5%).

## Limitations

One global temperature with no geography or deep ocean; a quadratic albedo with no stable cold state; parameters close to the fold; a 25-year satellite record dominated by cloud variability; observational uncertainties not propagated into the model comparison; a 5% gap in the critical rate whose cause is not identified.

## References

- Ashwin, P., Wieczorek, S., Vitolo, R. and Cox, P. (2012) Tipping points in open systems: bifurcation, noise-induced and rate-dependent examples in the climate system. *Phil. Trans. R. Soc. A*, 370, 1166–1184. doi:10.1098/rsta.2011.0306
- Ritchie, P.D.L., Clarke, J.J., Cox, P.M. and Huntingford, C. (2021) Overshooting tipping point thresholds in a changing climate. *Nature*, 592, 517–523. doi:10.1038/s41586-021-03263-2
- Ritchie, P., Karabacak, Ö. and Sieber, J. (2019) Inverse-square law between time and amplitude for crossing tipping thresholds. *Proc. R. Soc. A*, 475, 20180504. doi:10.1098/rspa.2018.0504
- Morice, C.P. et al. (2021) An updated assessment of near-surface temperature change from 1850: the HadCRUT5 data set. *J. Geophys. Res. Atmos.*, 126, e2019JD032361. doi:10.1029/2019JD032361
- Forster, P. et al. (2021) The Earth's energy budget, climate feedbacks, and climate sensitivity. In *Climate Change 2021: The Physical Science Basis*, IPCC AR6 WGI, 923–1054. doi:10.1017/9781009157896.009

## Acknowledgements

CERES EBAF data were obtained from the NASA Langley Research Center Atmospheric Science Data Center. HadCRUT5 data were downloaded from the Met Office Hadley Centre; the dataset is produced jointly by the Met Office Hadley Centre and the Climatic Research Unit, University of East Anglia.

I set up the computing environment, obtained the data, ran every script and test, checked the results against the published paper, and interpreted the findings.

## Author

Rajneesh, December 2026