# Are the healthy people in this kidney disease dataset real?

![Two blood tests that should move together, in real people and in the dataset](chart.png)

The [UCI Chronic Kidney Disease dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) has 250 kidney patients and 150 people without kidney disease. It has been online since 2015 and is widely used to train models that detect kidney disease.

Hemoglobin and packed cell volume both measure the red cells in the same blood sample, so in real people they rise and fall together. In this dataset's non-CKD group, they don't.

| Group | People | Correlation |
|---|---|---|
| Kidney patients in the dataset | 183 | 0.95 |
| Real people (US health survey), same ranges | 4,547 | 0.93 |
| **Non-CKD group in the dataset** | **144** | **0.04** |

Counts are people with both values recorded.

Other signs:

- 19 of the 144 have a hemoglobin-to-cell-volume ratio (MCHC) above 38, which usually means a lab error. None of 8,117 survey participants do.
- Randomly re-pairing the two values across the group gives results that look just like the original rows.
- 41 of 145 sodium values are exactly 135 or 150, the lowest and highest in the group.

## Run it

```
pip install pandas numpy
python3 kidney_dataset_check.py
```

## What this does not show

It doesn't show how this happened or that anyone meant to mislead. The values could have been simulated, filled in from normal ranges, or shuffled to protect privacy. If you know how this group was collected, please open an issue and I'll update this page.

## How it was found

I asked Claude (Opus 5.5) to look for suspicious data, and it found this one. The code is here so anyone can check it.

## Data

- `data/kidney_disease.csv`: Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). Chronic Kidney Disease. UCI Machine Learning Repository. https://doi.org/10.24432/C5G020 (CC BY 4.0). This is the Kaggle copy, which adds an id column.
- `data/nhanes_2015_2016_hgb_hct.csv`: hemoglobin and hematocrit columns from CDC NHANES 2015-2016.
