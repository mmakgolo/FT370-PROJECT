# FT370 · Financial NLP and portfolio construction

This project applies natural language processing to earnings calls and SEC filings. It compares Coinbase and Robinhood disclosures, then tests how filing sentiment changes the weights of a momentum long–short portfolio.

| Notebook | Analysis |
| --- | --- |
| [Part 1 · Financial text analysis](01-financial-text-analysis.ipynb) | Loughran–McDonald sentiment, negation, Gunning Fog readability, and comparisons of prepared remarks, Q&A, and executive speech. Bag-of-words and TF-IDF cosine similarity compare the MD&A and risk-factor sections of 2023 and 2024 annual filings. |
| [Part 2 · Filing sentiment and portfolios](02-filing-sentiment-and-portfolios.ipynb) | A momentum benchmark and a sentiment-tilted version with a market regime rule. Compares performance, factor regressions, and historical tail risk. |

## Setup

From the repository root, use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader cmudict
python -m jupyterlab
```

Both notebooks read from `data/` by default. If you have the original project ZIP, extract it outside the repository and set `FT370_DATA_DIR` to its `PROJECT/` folder before starting Jupyter. You can also place the inputs inside the gitignored `data/` directory.

### Part 1 · Transcripts, annual filings, and dictionary

- Keep the earnings-call PDFs and annual filing HTML files in their original `COINBASE/` and `ROBINHOOD/` folders. The notebook lists the exact filenames in its path cells.
- Add `Loughran-McDonald_MasterDictionary_1993-2024.csv` to the data directory. The original ZIP does not include this file. If you use a different edition, set `FT370_LM_DICTIONARY` to the path to that CSV before starting Jupyter. The dictionary edition can affect the scores. [Notre Dame Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)

### Part 2 · Cached data or a live rebuild

The default path uses the four Parquet files in the archive's `raw/` folder and does not contact SEC or Yahoo Finance. Keep the original filenames with snapshot ID `20251214_053004`. Set `FT370_SNAPSHOT_ID` to load a different set.

```text
data/raw/
  fama_factors_20251214_053004.parquet
  lm_10x_20251214_053004.parquet
  px_wide_20251214_053004.parquet
  sec_map_20251214_053004.parquet
```

To rebuild the snapshot, place `Loughran-McDonald_10X_Summaries_1993-2024.csv`, `Developed_3_Factors.csv`, and `Developed_MOM_Factor.csv` in the data directory. Use the original CSVs when reproducing the archived study. Set `FT370_SEC_USER_AGENT` to your name and contact email, then set `REBUILD_SNAPSHOT = True` in the notebook and run from the top. A live rebuild uses the current SEC ticker map and available Yahoo Finance history, so its coverage can differ from the archived snapshot. [Notre Dame 10-X summaries](https://sraf.nd.edu/sec-edgar-data/lm_10x_summaries/) · [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

The optional gross-exposure experiment is preserved in Part 2's appendix as draft code. The main analysis cells use the original portfolio rules.

The data files, vendor transcripts, and cached datasets remain external to the repository.
