# When Disclosure Dates and Prices Diverge: Evidence from the Funeral Rule

Replication package for

> Canann, Taylor J. (2026). *When Disclosure Dates and Prices Diverge: Evidence from the Funeral Rule.* Revised version, November 2026. Working paper, SSRN 7548560. <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7548560>

**The question.** Does an unchanged effective date on a price list mean unchanged prices?

**The data.** The FTC Funeral Rule requires every funeral provider's General Price List (GPL) to carry a date. The paper compares that date with the prices on the list. It uses 348 annual intervals, each the same Greater Austin funeral home in two consecutive consumer-group surveys (2013–2024), with Kansas City as a consistency check.

**The command.** One command reproduces every table, every appendix table and every number in the text, and checks each number in the manuscript against the computed value.

## Quick start

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

**Run time and checks.** The run takes about three minutes on a laptop and ends with `50/50 checks pass` and the manuscript's word count. Random procedures (wild-cluster bootstrap, block bootstrap, simulations) use fixed seeds.

**Requirements.**
- Python 3.11 or later.
- The pinned packages in `requirements.txt`.
- `pdftotext` from poppler-utils: one step reads the casket-price-list dates printed in the 2013–2020 survey PDFs.

**Optional, for the PDFs and number checks.**
- `latexmk` with a standard TeX Live installation builds the PDFs. Without LaTeX, every table is still written to `letter/manuscript/tables/` and every result to `letter/output/` and `letter/rr_output/`.
- `latexdiff` adds the tracked-changes version.

## Versions of the paper built by `run_all.sh`

| File (in `letter/manuscript/`) | What it is |
|---|---|
| `manuscript.pdf` (`manuscript.tex`) | Revised journal manuscript, with the author's name: title page, abstract, text, statements, references, tables |
| `anon.pdf` (`anon.tex`) | The same manuscript without author details |
| `appendix.pdf` (`appendix.tex`) | Online appendix (Tables A1–A15) |
| `ssrn.pdf` (`ssrn.tex`) | Working-paper version: manuscript with the online appendix appended |
| `trackchanges/manuscript_trackchanges.pdf` (`.tex`) | Changes from the submitted version: deletions in red, additions in blue |
| `submitted_v1/manuscript_submitted.tex` | Source of the version first submitted (October 2026), used for the tracked-changes comparison |

## What is in the repository

```
run_all.sh                 one-command reproduction
requirements.txt           pinned Python packages
austin_pipeline/           Greater Austin data and the scripts that build the audited panel and base outputs
  raw_fcactx_surveys/      13 FCACTX survey publications, 2013-2024 and 2026 (no 2025 survey)
  inputs/                  audited establishment-year panel (pre-correction), logged cell corrections,
                           visual re-verification sample, source manifests with SHA-256 hashes
  source_results/          audit ledger of every interval initially flagged as same-date repricing
  apply_source_corrections.py, replicate_CEP*.py, phase3d_analysis.py, analysis.py,
  revision_analysis.py, adversarial_analysis.py
kansas_city/               Kansas City aggregate files (FCA of Greater Kansas City 2018, 2020, 2023 surveys),
                           definition crosswalk, source manifest, and kc_validation.py
letter/
  el_analysis.py           2x2 table, sensitivity/specificity/J, list-age regressions, two-year intervals, KC metrics
  sim_and_bootstrap.py     block bootstrap (4,999 draws) and constant-hazard simulations with a perfectly measured date
  el_appendix.py           diagnostics by price, survey-noise tests, robustness rows
  build_el_tables.py       Tables 1-2 of the submitted version (kept for the tracked-changes comparison)
  rr/                      analyses and builds for the revision
    parse_cpl_dates.py       reads the casket-price-list (CPL) date printed next to each GPL date, 2013-2020
    rr_analysis.py           each price separately; burial and cremation misses; ownership; period; sample flow;
                             missing data; Kansas City confidence intervals; frequency and timing; thresholds
    rr_analysis2.py          ownership regressions; single-price intervals; list-age simulation with a misclassified date
    build_rr_tables.py       Tables 1-2 of the revised manuscript
    build_rr_appendix.py     online appendix text and Tables A1-A15
    build_ms.sh              builds the manuscript, counts words, checks numbers
    wordcount_rr.py          word count by component (AEL limit: 2,000 words including references and captions)
    check_rr_numbers.py      checks every number in the text against the computed output
    build_trackchanges.sh    tracked-changes version (latexdiff); flatten_ifdefined.py resolves build switches
  manuscript/              LaTeX sources, generated tables, PDFs
  output/, rr_output/      all computed results (JSON/CSV)
docs/                      Austin survey-year definition crosswalk; SHA-256 checksums of all data files
```

## Where each result comes from

| Paper item | Produced by | File |
|---|---|---|
| Table 1 (date signal by price, with bootstrap intervals) | `rr/rr_analysis.py` | `letter/rr_output/rr_results.json` (`T1_by_measure`) |
| Table 2 (ownership: rates and regressions) | `rr/rr_analysis2.py` | `letter/rr_output/rr_results2.json` (`ownership`) |
| Burial swings and casket-list dates (Section 3.1; Table A6) | `rr/parse_cpl_dates.py`, `rr/rr_analysis.py` | `letter/rr_output/cpl_dates.csv`, `T1_burial_same_date_*.csv` |
| Cremation misses by pattern (Table A7) | `rr/rr_analysis.py`, `rr/rr_analysis2.py` | `letter/rr_output/T1_dc_same_date_events_classified.csv` |
| Robustness, thresholds, single-price intervals (Section 3.2; Table A8) | `austin_pipeline/`, `el_appendix.py`, `rr/` | `adversarial_output/`, `letter/output/appendix.json`, `rr_output/` |
| Sample flow, missing data, excluded establishments (Section 2; Tables A1–A3) | `rr/rr_analysis.py`, `rr/build_rr_appendix.py` | `letter/rr_output/rr_results.json` (`T3_*`) |
| Kansas City with confidence intervals (Section 3.4; Table A4) | `el_analysis.py`, `rr/rr_analysis.py` | `letter/output/kc_signal_metrics.csv`, `rr_results.json` (`T4_*`) |
| Period comparison (Section 3.2; Table A12) | `rr/rr_analysis.py` | `rr_results.json` (`T12_*`) |
| List age and simulations (Section 3.3; Tables A13–A15) | `el_analysis.py`, `sim_and_bootstrap.py`, `rr/rr_analysis2.py` | `letter/output/list_age_tests.csv`, `sim_boot.json`, `rr_results2.json` |
| Frequency and timing (Section 3.4) | `rr/rr_analysis.py` | `rr_results.json` (`T8`) |
| Every number in the text | `rr/check_rr_numbers.py` | printed by `run_all.sh` |

## Data and provenance

### Greater Austin

**The surveys.** The Funeral Consumers Alliance of Central Texas (FCACTX, formerly the Austin Memorial and Burial Information Society) publishes an annual price survey of funeral establishments in Bastrop, Caldwell, Hays, Travis and Williamson counties. `raw_fcactx_surveys/` holds the 13 publications used.

**Public copies.** They are disclosure-safe copies: the numeric content is unchanged, and PDF author metadata and any private source-person details were removed where identified. `inputs/raw_survey_manifest.csv` records the hashes of the original files. `inputs/public_source_manifest.csv` maps each original to its public copy. `docs/SHA256SUMS.txt` lists the public copies in this repository.

**Starting point.** The analysis starts from an **audited transcription** of those publications (`inputs/analytic_panel_pre_adversarial.csv`: 674 establishment-year records, 73 telephone identifiers), not from automatic re-extraction of the PDFs. `apply_source_corrections.py` applies three logged, page-referenced cell corrections (`inputs/adversarial_cell_corrections.csv`) and rebuilds the lags and change flags.

**Casket-list dates.** The one exception is the casket-price-list date, which `rr/parse_cpl_dates.py` reads from the survey PDFs using the audited GPL date and telephone number as anchors.

**The audit trail.**
- `source_results/`: all 45 intervals initially flagged as same-date repricing were checked against the survey pages. Five were false flags: four row-alignment errors and one date-parsing error.
- `inputs/visual_reverification.csv`: ten randomly selected final flags (seed 20260907) and two targeted cases were rechecked against the survey pages.

**Limits.**
- The audit verifies consistency with the published survey pages, not with every underlying provider document.
- The panel's embalming and service-composite columns are not audited and are not used in the paper.
- The 2026 wave is in the panel but is not used.

### Kansas City

`kansas_city/` contains the aggregate comparison files derived from the Funeral Consumers Alliance of Greater Kansas City's 2018, 2020 and 2023 survey publications. Dates are month-level, and records that the 2020 publication marks as carried forward from 2018 are excluded.

The paper's Kansas City numbers are read from `kc_market_specific_associations.csv`. To regenerate those aggregates from the establishment-level transcription, run:

```sh
python kansas_city/kc_validation.py --input kansas_city/kc_later_audited_records.csv --out kansas_city/
```

> **Not yet included:** the establishment-level Kansas City transcription (`kc_later_audited_records.csv`) and the three FCA-GKC survey PDFs. FCA-GKC has authorized their redistribution; they will be added to `kansas_city/`.

## Naming notes

- **The `CEP` scripts.** The scripts in `austin_pipeline/` come from an earlier, longer draft of this study, and file names containing `CEP` refer to that draft. They also compute statistics the paper does not use. The paper uses only the outputs listed above.
- **The `el_` scripts.** These come from the first submitted version of the letter. The revision reuses their outputs and adds the scripts in `letter/rr/`.

## Permissions and license

See `DATA_PERMISSIONS.md`. The survey publications remain the copyright of the issuing organizations and are redistributed here with their permission. Code is released under the MIT License (`LICENSE`).

## Citation

Please cite the paper (see `CITATION.cff`) and credit the Funeral Consumers Alliance of Central Texas and the Funeral Consumers Alliance of Greater Kansas City as the sources of the survey data.

Contact: Taylor J. Canann, Department of Economics and Finance, College of Business, Louisiana Tech University, tcanann@latech.edu
