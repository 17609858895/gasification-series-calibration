# Series calibration of biomass gasification models

Analysis code for *Predicting biomass gasification in unseen experiments with machine learning: Origin of the error and correction with one calibration run*. The models predict the yields of H2, CH4, CO2 and CO from feedstock composition, temperature, steam-to-biomass ratio and equivalence ratio. They are evaluated on withheld experimental series, corrected with one to three calibration runs, and applied without refitting to independent studies.

## Input data

The input data are not included. Download the files from the repositories of the original authors and place them in `data/`.

| File | Source | SHA-256 |
|---|---|---|
| `Gasification_syngas.csv`, `No_catalyst_phase.csv` | [Li et al. 2023](https://github.com/JieLi-LJPLJ/Understanding-and-optimizing-biomass-waste-gasification-with-machine-learning), [article](https://doi.org/10.1016/j.gce.2022.05.006) | `3067b2ae…db37cd`, `6313dca9…d9bc62b` |
| `20220810_Dataset_Gasification_Ascher.xlsx` | [Ascher et al. 2022](https://github.com/SimonAscher/Interpretable-Machine-Learning-to-Model-Biomass-and-Waste-Gasification) (folder `data`), [article](https://doi.org/10.1016/j.biortech.2022.128062) | `87ede4e4…100e9a` |

## Run

Use Python 3.12 and run the commands from the repository root. The number of parallel processes can be set with the environment variable `NJOBS`.

```sh
python -m pip install -r requirements.txt
```

The folder `results/` contains the output of all steps, so any later step can be run without repeating the earlier ones. Step 06 is the exception: it takes several hours and writes the per-run predictions that steps 08, 09 and 11 read.

```sh
python scripts/00_reproduce_li2023.py            # published model
python scripts/01_benchmark_22models.py --adm    # 22 algorithms, two validation schemes
python scripts/12_equilibrium_nasa7.py           # chemical equilibrium
python scripts/06_final_pipeline.py              # super learner, calibration, intervals
python scripts/07_phase_replication.py           # char, tar and gas yields
python scripts/11_transfer_comparators.py        # level and response errors, reference rules
python scripts/13_external_transfer.py           # super learner applied to the independent studies
FEAT=nine python scripts/14_reactor_descriptors.py
FEAT=reactor python scripts/14_reactor_descriptors.py
python scripts/17_calibration_point.py           # position of the calibration run
python scripts/18_external_calibration.py        # calibration in the independent studies
python scripts/20_external_intervals.py
python scripts/19_offset_origin.py               # variance components, transfer between feedstocks
python scripts/21_reactor_descriptor_test.py
python scripts/22_learning_curve.py
python scripts/24_bed_change.py
python scripts/26_central_run.py
python scripts/27_retraining_and_energy.py
SET=main python scripts/15_within_series_response.py
SET=ext python scripts/15_within_series_response.py
python scripts/03_causal_dml.py                  # double machine learning
python scripts/23_external_order.py              # ranking of operating conditions
python scripts/25_order_difference.py
python scripts/28_leave_one_study_out.py         # influence of single studies
python scripts/29_misordered_pairs.py            # yield differences of pairs in the wrong order
python scripts/30_selection_reference.py         # highest-temperature rule, random choice, direction of the response
python scripts/31_nested_without_study.py        # variance components without one study
```

Steps 08 and 09 evaluate additional inputs and the expected effect of shrinkage, and step 16 repeats the calibration with alternative data choices, for example `python scripts/16_sensitivity.py base cond_mean group_0.5`. The figures are drawn with `fig01_data_and_design.py` to `fig06_operating_response.py` and `figs_supplementary.py` at a width of 146 mm (style in `figstyle_main.py`, colours in `figstyle.py`), and are saved in `figures/`.

## Contents

- `scripts/common.py` loads the main compilation, applies the element balance, assigns runs to series and defines the algorithms.
- `scripts/ext_data.py` converts the independent compilation to the same basis.
- `scripts/thermo.py` contains the thermodynamic functions and the Gibbs energy minimisation.
- `results/` contains the numerical results reported in the article and its supplementary tables. Files with `ext_` refer to the independent compilation and files with `phase_` to char, tar and gas. In these files, `stack` is the super learner, `linear` is the linear model with common slopes, `EB` marks the shrunk offset and `naive` the full offset.
