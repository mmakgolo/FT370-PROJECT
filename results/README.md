# FT370 Part 2 · WRDS backtest results

On the same 199 holding months, replacing one-month momentum with compounded 12-month momentum raised the WRDS benchmark’s annualized excess Sharpe from **−0.262 to 0.515**. The filing-sentiment tilt earned a lower annualized excess return than the benchmark in every WRDS specification shown below. Every 95% interval for the difference spans zero.

## January 2008 through December 2024

| WRDS specification | Observed months | Benchmark excess Sharpe | Tilt excess Sharpe | Tilt minus benchmark, annualized | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Compounded 12-month momentum** | **201** | **0.551** | **0.356** | **−1.51 pp** | **[−6.53, +3.50] pp** |
| Prior months 2–12, skipping the most recent month | 201 | 0.676 | 0.488 | −0.97 pp | [−5.73, +3.78] pp |
| Compounded 12-month momentum, +500% stock-return cap | 201 | 0.567 | 0.396 | −1.20 pp | [−6.00, +3.60] pp |
| Compounded 12-month momentum, complete CRSP signal inputs | 202 | 0.548 | 0.352 | −1.52 pp | [−6.49, +3.45] pp |
| Compounded 12-month momentum, historical issuer-name links | 203 | 0.545 | 0.358 | −1.01 pp | [−6.72, +4.70] pp |

The main benchmark and tilt earned annualized arithmetic excess returns of **7.40%** and **5.89%**. Three selected holdings had unavailable returns in three different months. The main estimates omit those months from both portfolios. Keeping the formation weights fixed and assigning zero to those three holding returns gives a difference of −1.63 pp across all 204 months. Intervals use a three-month Newey–West lag. Returns are before trading and borrow costs.

![Excess Sharpe and annualized return differences for the WRDS specifications](ft370-wrds-sensitivity.png)

## Data and timing

- **Security identity.** Effective-dated CRSP–Compustat links map historical SEC CIKs through GVKEYs to permanent CRSP security IDs. They matched 777,746 of 792,299 eligible formation records (98.2%). The extract’s historical CIK coverage starts in April 2007, so the main sample starts in January 2008. A separate sensitivity uses dated exact issuer-name matches from filings and CRSP name history. [CRSP–Compustat data guide](https://wrds-www.wharton.upenn.edu/documents/402/CRSP-Compustat_Merged_Database_Data_Guide_9efDcmD.pdf#page=36)
- **Holding month and returns.** Formation uses the last trading day of the prior month and filings dated before that day. Positions earn the next calendar month’s CRSP CIZ total return. The main selection included 1,310 holdings with delisting adjustments. The +500% sensitivity caps realized stock returns after selection, keeping the portfolio weights fixed. [WRDS CRSP CIZ methodology](https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/wrds-macro-compound-ciz/)
- **Portfolios and metrics.** Both arms use the same top and bottom 20% momentum sorts, the original lagged market regime rule, and 200% gross exposure. The tilt adjusts weights within each leg using filing sentiment. Both arms earn the holding month’s risk-free rate on collateral. Sharpe ratios use monthly excess returns, and the tilt’s return difference is calculated on paired observations.

## Original notebook audit

Only 382 of 8,426 selected holdings (4.5%) used the intended next calendar month’s return. The original code shifted across filing observations, producing same-month matches and returns measured many months later. A duplicate filing in September 2006 assigned a same-month stock return of +19,913% to a long position and produced a +2,831% benchmark month.

The archived comparison in the aggregate results aligns 153 nominal month labels. These labels represent intended holding months, while the realized intervals in the original results often differ. The 199-month WRDS comparison provides the direct test of changing the momentum window.

[Aggregate backtest results](ft370_results.json) · [Original notebook audit](original_audit.json)
