# Human Evaluation Protocol and Evaluator Backgrounds

This document records the anonymized evaluator backgrounds, evaluation protocol, rating dimensions, and statistical analysis procedure for the human evaluation reported in **Section 4.5** and **Table 14** of the Req2Inst manuscript.

Raw questionnaires, individual rating sheets, and case study materials are archived publicly on Zenodo:

- **Zenodo Archive:** https://zenodo.org/records/24889963 (DOI: `10.5281/zenodo.24889963`)

## 1. Anonymized Evaluator Backgrounds

A total of **11** participants were recruited for the study: **4** industry practitioners (`P01`–`P04`) and **7** postgraduate students (`P05`–`P11`). All personal contact information, timestamps, and geographic identifiers are excluded to preserve participant privacy.

| Participant ID | Professional Identity | Age Group | Cohort Role |
| --- | --- | --- | --- |
| `P01` | Industry practitioner | 30–35 | Software / engineering practitioner |
| `P02` | Industry practitioner | 26–30 | Software / engineering practitioner |
| `P03` | Industry practitioner | 35–40 | Software / engineering practitioner |
| `P04` | Industry practitioner | 26–30 | Software / engineering practitioner |
| `P05` | Postgraduate student | 20–25 | Software engineering / CS graduate researcher |
| `P06` | Postgraduate student | 20–25 | Software engineering / CS graduate researcher |
| `P07` | Postgraduate student | 20–25 | Software engineering / CS graduate researcher |
| `P08` | Postgraduate student | 20–25 | Software engineering / CS graduate researcher |
| `P09` | Postgraduate student | 26–30 | Software engineering / CS graduate researcher |
| `P10` | Postgraduate student | 26–30 | Software engineering / CS graduate researcher |
| `P11` | Postgraduate student | 26–30 | Software engineering / CS graduate researcher |

**Cohort Summary:**
- Total evaluators: **11** (`4` industry practitioners, `7` postgraduate students).
- Age distribution: `20–25` (`4`), `26–30` (`5`), `30–35` (`1`), `35–40` (`1`).

## 2. Evaluation Protocol

- **Sampled Instances:** `100` requirement instances randomly sampled from the test set covering Text, Image, and FlowChart requirements.
- **Evaluated Methods:** `Template Filling`, `Zero-shot LLM`, `LoRA (Task-Specific)`, and `Req2Inst` (`Multi-Expert LoRA`).
- **Blinding & Randomization:** Each generated instruction was presented alongside its original requirement in a structured questionnaire with method identities concealed and presentation order randomized to reduce order and identity bias.
- **Independent Rating:** All `11` participants independently rated every generated instruction on a 5-point ordinal Likert scale (`1 = very poor` to `5 = excellent`).

## 3. Rating Dimensions

1. **Clarity:** Whether the instruction is easy to understand and unambiguous.
2. **Completeness:** Whether all necessary steps and constraints from the requirement are included.
3. **Usability:** Perceived suitability of the instruction for direct use on a crowdsourcing platform without further modification.

## 4. Statistical Analysis and Reproducibility

- **Inter-Rater Agreement:** Computed via Krippendorff's ordinal alpha on individual ratings (`Req2Inst`: `0.0783` Clarity, `0.0315` Completeness, `0.0712` Usability), reflecting individual-item rating variability alongside high favorable rating proportions (`>= 4`: `90.64%`, `91.00%`, `88.64%`).
- **Paired Hypothesis Testing:** For each method and dimension, ratings are first averaged across the `100` instances per participant to obtain `11` paired participant-level mean scores, then compared via two-sided Wilcoxon signed-rank tests (`Req2Inst` vs. `LoRA (Task-Specific)`: `p = 0.0244`, `0.0010`, `0.0010`).

Reproduce these statistics offline from the downloaded Zenodo spreadsheets without retaining PII:

```bash
# 1. Strip non-allowlisted respondent columns and convert spreadsheets to anonymized numeric JSON
python scripts/evaluation/convert_human_eval_excel.py wide \
  --rater-means path/to/local_rater_means.xlsx \
  --krippendorff path/to/local_item_ratings.xlsx \
  --mapping-json config/human_eval_field_mapping.example.json \
  --output-json outputs/anonymized_human_ratings.json

# 2. Compute mean, SD, Krippendorff's ordinal alpha, and paired two-sided Wilcoxon signed-rank tests
python scripts/evaluation/human_eval_stats.py --input-json outputs/anonymized_human_ratings.json
```
