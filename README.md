# neptune_hazes_evolution_vis

Bright-cloud detection and masking across a 30-year Hubble Space Telescope archive of Neptune, used in **Zorzi, A., Molter, E. M., de Pater, I., Luszcz-Cook, S. H., & Wong, M. H., "Evolution of Neptune's troposphere in 1994–2025 based on HST observations"** (in review).

## The problem

To measure how Neptune's background haze evolves over three decades you have to measure reflectivity in cloud-free regions. Discrete bright methane clouds are far brighter than the background, appear and disappear between epochs, and move across latitudes — so leaving them in biases every disk-averaged and latitudinal trend you try to extract.

The archive spans 1,300+ WFPC2 and WFC3 images across two instrument generations and eleven filters. Masking those features by hand, frame by frame, is not practical at that scale. This code does it automatically.

## What's in this repository

| File | Purpose |
|---|---|
| `automatic_cloud_detection.py` | Detects and masks discrete bright cloud features frame by frame, separating them from the background haze |
| `manual_cloud_detection.py` | Manually guided variant of the same masking, for frames the automatic pass does not handle cleanly |
| `cloud_data_deproj.inp` | Deprojected cloud data input |
| `irwin22_aer1.txt` … `irwin22_aer4.txt` | Aerosol scattering property tables from Irwin et al. (2022), used in the radiative transfer modelling |

## What it enables

With bright clouds masked, background aerosol reflectivity can be tracked from 90°S to 50°N over 1994–2025. That analysis shows reflectivity increasing in the blue filter (F467M, probing 2–4 bar) between 1994 and 2002 with no matching increase in the methane band, and both staying stable after 2009 except at southern mid-latitudes. Radiative transfer modelling of the cloud-free regions then supports a two-layer haze structure: an optically thin upper layer near 1.6 bar above a thicker lower layer.

## Running

Python 3 with NumPy, SciPy and Matplotlib.


## A note on scope

This is the masking and detection stage only. The HST reduction pipeline upstream of it (geometric distortion and cosmic-ray correction, image navigation and projection, conversion of raw counts to calibrated reflectivity) and the radiative transfer retrieval downstream are not in this repository.
