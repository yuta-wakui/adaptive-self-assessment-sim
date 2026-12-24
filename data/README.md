# Data Specification

This directory contains sample datasets for running simulations.

## Directory structure

```
data
    ├── README.md
    ├── sample
    │   ├── ssa
    │   │   └── ssa_data_sample.csv
    │   └── dsa
    │       └── dsa_data_sample.csv
    └── matched
        ├── sample_summary.csv
        ├── sample_removed_rows.csv
        ├── ssa
        │   └── sample
        │       └── sample.csv
        └── dsa
            └── sample
                └── sample.csv
```

- `sample/` : Public toy datasets for quick testing.
- `raw/ssa/`, `raw/dsa/` : Local input datasets, one folder per dataset (not tracked).
- `matched/ssa/`, `matched/dsa/` : Matched SSA and Matched DSA built by
  [notebooks/prepare_matched_datasets.ipynb](../notebooks/prepare_matched_datasets.ipynb),
  with the summary and the removed rows of each dataset in `matched/`.
  Only the files built from the public sample (`sample`) are tracked.
- Real datasets are not included in this repository.

---

## SSA Dataset

File: [ssa_data_sample.csv](sample/ssa/ssa_data_sample.csv)


Each row represents one user.

| Column | Type | Description |
|------|------|--------------|
| user_id | int | Unique user identifier |
| overall_score | int | Ground-truth overall evaluation score (1-4) |
| reflection_length | int | Length of free-text reflection (character count) |
| item_1 ~ item_15 | int | Responses to individual evaluation items (0-2) |

---

## DSA Dataset

File: [dsa_data_sample.csv](sample/dsa/dsa_data_sample.csv)


Each row represents one user with both past and current information.

| Column | Type | Description |
|------|------|--------------|
| user_id | int | Unique user identifier |
| past_overall_score | int | Overall score from past evaluation (1-4) |
| past_reflection_length | int | Past reflection length (character count) |
| past_item_1 ~ past_item_15 | int | Past responses to evaluation items (0-2) |
| current_overall_score | int | Ground-truth current overall score (1-4) |
| current_reflection_length | int | Current reflection length (character count) |
| current_item_1 ~ current_item_15 | int | Current responses to evaluation items (0-2) |

---

## Notes

- These sample datasets are **synthetically generated** and are **not based on real user data**.
- The following information is required for running the simulations:
  - User identifier  
  - Overall evaluation score  
  - Individual item responses  
- Column names do **not** need to match exactly, as they can be customized via the configuration file [configs/template.yaml](../configs/template.yaml).