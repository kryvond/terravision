# Per-class error analysis (held-out test set)

Prototype benchmark on EuroSAT-MS; not production accuracy.

## Top confusions

| True | Predicted | Tiles | % of true class |
|---|---|---:|---:|
| PermanentCrop | Highway | 18 | 4.8% |
| Highway | Industrial | 17 | 4.5% |
| Highway | Residential | 16 | 4.3% |
| AnnualCrop | PermanentCrop | 15 | 3.3% |
| AnnualCrop | Highway | 15 | 3.3% |
| Highway | River | 14 | 3.7% |
| Residential | Industrial | 12 | 2.7% |
| Highway | PermanentCrop | 12 | 3.2% |
| PermanentCrop | HerbaceousVegetation | 11 | 2.9% |
| Highway | Pasture | 10 | 2.7% |
| River | Highway | 9 | 2.4% |
| Industrial | Highway | 9 | 2.4% |

## Reading the errors

- Highway is the weakest class: narrow linear features at 10 m mix with surrounding Residential/Industrial/River pixels.
- AnnualCrop vs PermanentCrop/Pasture confusions are expected single-date: crop stage and season change spectral signatures.
- Forest and SeaLake are spectrally distinct and near-perfect; do not generalise that to mixed classes.
