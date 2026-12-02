# FT370 · Financial NLP and portfolio construction

This project applies natural language processing to earnings calls and SEC filings. It compares Coinbase and Robinhood disclosures, then tests how filing sentiment changes the weights of a momentum long–short portfolio.

| Notebook | Analysis |
| --- | --- |
| [Part 1 · Financial text analysis](01-financial-text-analysis.ipynb) | Loughran–McDonald sentiment, negation, Gunning Fog readability, and comparisons of prepared remarks, Q&A, and executive speech. Bag-of-words and TF-IDF cosine similarity compare the MD&A and risk-factor sections of 2023 and 2024 annual filings. |
| [Part 2 · WRDS filing sentiment and portfolios](02-wrds-filing-sentiment-and-portfolios.ipynb) | Corrected momentum backtest using CRSP monthly total returns, dated CRSP–Compustat security links, and exact next-month holding returns. |
| [Archived Part 2 notebook](02-filing-sentiment-and-portfolios.ipynb) | Original Yahoo Finance and SEC ticker-map experiment, retained as a baseline for the timing audit. |

## WRDS results

On the same 199 holding months, compounding 12 months of momentum raised the benchmark's annualized excess Sharpe from **−0.26 to +0.51**. In the main 2008–2024 run, the benchmark's Sharpe was **0.55** and the sentiment tilt's was **0.36**. The tilt trailed by **1.51 percentage points per year** before costs. Its 95% confidence interval ran from −6.53 to +3.50 points. [Full results, audit, and sensitivity chart](results/README.md)

## Setup

From the repository root, use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader cmudict
python -m jupyterlab
```

The WRDS notebook displays the checked-in results without local source data. To rerun the analyses, place the original ZIP's `PROJECT/` contents in the gitignored `data/` directory, or extract them separately and set `FT370_DATA_DIR` to the extracted `PROJECT/` folder before starting Jupyter.

### Part 1 · Transcripts, annual filings, and dictionary

- Keep the earnings-call PDFs and annual filing HTML files in their original `COINBASE/` and `ROBINHOOD/` folders. The notebook lists the exact filenames in its path cells.
- Add `Loughran-McDonald_MasterDictionary_1993-2024.csv` to the data directory. The original ZIP does not include this file. If you use a different edition, set `FT370_LM_DICTIONARY` to the path to that CSV before starting Jupyter. The dictionary edition can affect the scores. [Notre Dame Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)

### Part 2 · Reproduce the WRDS backtest

Use the four original Parquet files in the archive's `raw/` directory with snapshot ID `20251214_053004`. The filing summaries and developed-market factors feed the corrected run. The archived Yahoo prices and SEC map are inputs to the archive comparison.

Run the extractor with a WRDS login that has CRSP CIZ and CRSP–Compustat Merged access. Pass your username with `--username` or set `WRDS_USERNAME`. PostgreSQL reads the password from its standard password file or the file configured in `PGPASSFILE`.

```sh
python backtest/wrds_extract_ft370.py --out-dir data/wrds
python backtest/ft370_backtest.py --archive data/raw --baseline backtest/original_monthly.csv --wrds data/wrds --check-complete-returns --out data/ft370_rerun.json
python -m unittest discover -s backtest -p "test_*.py"
```

In the WRDS notebook, set `RERUN = True` to run the same analysis locally. Set `FT370_WRDS_DIR` if the WRDS extracts live outside `data/wrds`.

To reproduce the historical issuer-name sensitivity, add `--include-name-history` to the extractor command and run the following from the repository root.

```sh
python backtest/ft370_name_link.py --filings data/raw/lm_10x_20251214_053004.parquet --names data/wrds/wrds_security_names.csv.gz --out data/wrds/wrds_name_cik_links.csv.gz --diagnostics data/wrds/name_link_diagnostics.json
```

Add `--name-links data/wrds/wrds_name_cik_links.csv.gz` to the backtest command. The notebook detects that file automatically. To regenerate the chart, run `python backtest/plot_ft370.py data/ft370_rerun.json data/ft370-wrds-sensitivity.png`.

### Archived Part 2 · Original snapshot and live rebuild

The default path uses the four Parquet files in the archive's `raw/` folder and does not contact SEC or Yahoo Finance. Keep the original filenames with snapshot ID `20251214_053004`. Set `FT370_SNAPSHOT_ID` to load a different set.

```text
data/raw/
  fama_factors_20251214_053004.parquet
  lm_10x_20251214_053004.parquet
  px_wide_20251214_053004.parquet
  sec_map_20251214_053004.parquet
```

To rebuild the snapshot, place `Loughran-McDonald_10X_Summaries_1993-2024.csv`, `Developed_3_Factors.csv`, and `Developed_MOM_Factor.csv` in the data directory. Use the original CSVs when reproducing the archived study. Set `FT370_SEC_USER_AGENT` to your name and contact email, then set `REBUILD_SNAPSHOT = True` in the notebook and run from the top. A live rebuild uses the current SEC ticker map and available Yahoo Finance history, so its coverage can differ from the archived snapshot. [Notre Dame 10-X summaries](https://sraf.nd.edu/sec-edgar-data/lm_10x_summaries/) · [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

The archived notebook preserves the original portfolio rules and the draft gross-exposure experiment for the [timing audit](results/README.md).

The repository includes aggregate results and the archived portfolio-level baseline. Raw WRDS extracts, security links, filing datasets, vendor transcripts, and login credentials stay local.
