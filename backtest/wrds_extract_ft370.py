"""Download the WRDS inputs for FT370 Part 2 into a local directory."""

import argparse
from contextlib import closing
from datetime import date
import gzip
import os
from pathlib import Path

import psycopg2


START_DATE = date(1992, 1, 1)

LINK_START_DATE = date(1993, 1, 1)

END_DATE = date(2024, 12, 31)

FORMATION_CONDITION = """
    m.primaryexch IN ('N', 'A', 'Q')
    AND m.securitytype = 'EQTY'
    AND m.securitysubtype = 'COM'
    AND m.sharetype = 'NS'
    AND m.issuertype IN ('ACOR', 'CORP')
    AND m.usincflg = 'Y'
    AND m.conditionaltype = 'RW'
    AND m.tradingstatusflg = 'A'
    AND m.mthcap > 0
    AND m.mthprc > 0
"""

MONTHLY_QUERY = f"""
WITH eligible_securities AS (
    SELECT DISTINCT m.permno
    FROM crsp.msf_v2 AS m
    WHERE m.mthcaldt BETWEEN %(start)s AND %(end)s
      AND ({FORMATION_CONDITION})
)
SELECT m.permno, m.permco, m.mthcaldt AS date, m.mthret AS ret,
       m.mthcap AS market_cap, m.mthprc AS price, m.mthdelflg AS delist_flag,
       m.mthretflg AS return_flag,
       coalesce(({FORMATION_CONDITION}), false) AS formation_eligible
FROM crsp.msf_v2 AS m
JOIN eligible_securities AS eligible USING (permno)
WHERE m.mthcaldt BETWEEN %(start)s AND %(end)s
"""

CCM_HISTORY_QUERY = """
WITH header_text AS (
    SELECT gvkey, btrim(hcik::text)::bigint AS cik,
           btrim(hchgdt::text) AS start_value, btrim(hchgenddt::text) AS end_value
    FROM crsp_a_ccm.comphist
    WHERE btrim(hcik::text) ~ '^[0-9]{1,10}$'
      AND btrim(hcik::text) !~ '^0+$'
), headers AS (
    SELECT gvkey, cik,
           CASE
               WHEN start_value ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$' THEN start_value::date
               WHEN start_value ~ '^[0-9]{4}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])$'
                   THEN to_date(start_value, 'YYYYMMDD')
               WHEN start_value = '-infinity' THEN %(start)s
           END AS header_start,
           CASE
               WHEN end_value ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$' THEN end_value::date
               WHEN end_value ~ '^[0-9]{4}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])$'
                   THEN to_date(end_value, 'YYYYMMDD')
               WHEN end_value IS NULL OR end_value IN ('', '99999999', 'infinity') THEN %(end)s
           END AS header_end
    FROM header_text
), link_intervals AS (
    SELECT h.cik, c.lpermno AS permno,
           greatest(h.header_start, c.linkdt, %(start)s) AS start_date,
           least(h.header_end, c.linkenddt, %(end)s) AS end_date
    FROM headers AS h
    JOIN crsp.ccmxpf_lnkhist AS c ON c.gvkey = h.gvkey
    WHERE h.header_start IS NOT NULL AND h.header_end IS NOT NULL
      AND c.lpermno > 0
      AND c.linktype IN ('LC', 'LU')
      AND c.linkprim IN ('P', 'C')
)
SELECT DISTINCT cik, permno, start_date, end_date
FROM link_intervals
WHERE start_date <= end_date
"""

SECURITY_NAMES_QUERY = """
SELECT DISTINCT n.permno, n.permco,
       greatest(n.secinfostartdt, %(start)s) AS start_date,
       least(n.secinfoenddt, %(end)s) AS end_date,
       upper(btrim(n.issuernm)) AS issuer_name,
       upper(btrim(n.securitynm)) AS security_name,
       upper(btrim(n.ticker)) AS ticker,
       upper(btrim(n.cusip)) AS cusip
FROM crsp.stksecurityinfohist AS n
WHERE n.secinfostartdt <= %(end)s
  AND (n.secinfoenddt IS NULL OR n.secinfoenddt >= %(start)s)
  AND n.permno > 0 AND n.permco > 0
  AND n.usincflg = 'Y'
  AND n.securitytype = 'EQTY'
  AND n.securitysubtype = 'COM'
  AND n.sharetype = 'NS'
  AND n.issuertype IN ('ACOR', 'CORP')
  AND n.primaryexch IN ('N', 'A', 'Q')
  AND nullif(btrim(n.issuernm), '') IS NOT NULL
"""

def copy_query(cur, query, params, destination):
    filename = destination.name
    partial = destination.with_suffix(destination.suffix + ".partial")
    print(f"Extracting {filename}", flush=True)
    command = cur.mogrify(f"COPY ({query}) TO STDOUT WITH (FORMAT CSV, HEADER)", params).decode("utf-8")
    with gzip.open(partial, mode="wt", encoding="utf-8", newline="", compresslevel=3) as file:
        cur.copy_expert(command, file)
    partial.replace(destination)
    print(f"Saved {filename} with {cur.rowcount:,} rows ({destination.stat().st_size:,} compressed bytes).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default=os.environ.get("WRDS_USERNAME"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--include-name-history", action="store_true")
    args = parser.parse_args()
    if not args.username:
        parser.error("provide --username or set WRDS_USERNAME")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    connection = psycopg2.connect(
        host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
        user=args.username, sslmode="require", connect_timeout=15,
        options="-c default_transaction_read_only=on",
    )
    with closing(connection) as conn, conn.cursor() as cur:
        cur.execute("SET statement_timeout = '10min'")
        monthly = {"start": START_DATE, "end": END_DATE}
        history = {"start": LINK_START_DATE, "end": END_DATE}
        copy_query(cur, MONTHLY_QUERY, monthly, args.out_dir / "wrds_monthly.csv.gz")
        copy_query(cur, CCM_HISTORY_QUERY, history, args.out_dir / "wrds_ccm_links.csv.gz")
        if args.include_name_history:
            copy_query(cur, SECURITY_NAMES_QUERY, history, args.out_dir / "wrds_security_names.csv.gz")


if __name__ == "__main__":
    main()
