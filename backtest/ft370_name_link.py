"""Build a conservative, dated issuer-name crosswalk for the FT370 WRDS sensitivity."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd


NS_PER_DAY = 86_400_000_000_000
STATE_CODES = (
    "AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS "
    "MT NC ND NE NH NJ NM NV NY OH OK OR PA PR RI SC SD TN TX UT VA VI VT WA WI WV WY"
).split()
STATE_SUFFIX = re.compile(r"/(?:" + "|".join(STATE_CODES) + r")/?\s*$")
NONWORD = re.compile(r"[^A-Z0-9]+")
LEGAL_SUFFIXES = {
    "CO", "COMPANY", "CORP", "CORPORATION", "INC", "INCORPORATED",
    "LIMITED", "LLC", "LLP", "LP", "LTD", "PLC",
}
DATE_COLUMNS = ["start_day", "end_day"]


@cache
def canonical_name(value):
    text = unicodedata.normalize("NFKD", value.strip().upper())
    text = "".join(letter for letter in text if not unicodedata.combining(letter))
    text = STATE_SUFFIX.sub("", text)
    text = text.replace("&", " AND ").replace("'", "").replace("’", "")
    tokens = NONWORD.sub(" ", text).split()
    if tokens and tokens[0] == "THE":
        tokens.pop(0)
    while tokens and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    compact = "".join(tokens)
    if len(compact) < 5 or not any(character.isalpha() for character in compact):
        return None
    return " ".join(tokens)


def day_number(dates):
    if dates.isna().any():
        raise ValueError("Historical identity dates cannot be missing")
    return dates.astype("int64") // NS_PER_DAY


def consecutive_segments(spans):
    """Yield inclusive day ranges with a constant set of distinct active identifiers."""
    changes = defaultdict(Counter)
    for start, end, identifier in spans:
        changes[start][identifier] += 1
        changes[end + 1][identifier] -= 1
    active = Counter()
    previous = None
    for day in sorted(changes):
        if active:
            yield previous, day - 1, tuple(active)
        for identifier, change in changes[day].items():
            active[identifier] += change
            if active[identifier] == 0:
                del active[identifier]
        previous = day


def append_segment(segments, start, end, *identifiers):
    if segments and segments[-1][1] + 1 == start and segments[-1][2:] == identifiers:
        segments[-1] = (segments[-1][0], end, *identifiers)
    else:
        segments.append((start, end, *identifiers))


def name_spells(securities):
    named = securities.loc[securities["match_name"].notna()]
    unique_spells = []
    date_ambiguous_spells = 0
    for name, rows in named.groupby("match_name", sort=False):
        segments = []
        spans = rows[[*DATE_COLUMNS, "permco"]].itertuples(index=False, name=None)
        for start, end, members in consecutive_segments(spans):
            if len(members) == 1:
                append_segment(segments, start, end, members[0])
            else:
                date_ambiguous_spells += 1
        unique_spells.extend((name, *segment) for segment in segments)
    spells = pd.DataFrame(unique_spells, columns=["match_name", *DATE_COLUMNS, "permco"])
    return spells, date_ambiguous_spells


def find_conflicts(evidence, key, linked_id):
    conflicts = {}
    for identifier, rows in evidence.groupby(key, sort=False):
        if rows[linked_id].nunique() < 2:
            continue
        spans = rows[[*DATE_COLUMNS, linked_id]].itertuples(index=False, name=None)
        intervals = []
        for start, end, members in consecutive_segments(spans):
            if len(members) > 1:
                append_segment(intervals, start, end)
        if intervals:
            conflicts[identifier] = intervals
    return conflicts


def unblocked_segments(start, end, blocked):
    for blocked_start, blocked_end in sorted(blocked):
        if blocked_end < start:
            continue
        if blocked_start > end:
            break
        if blocked_start > start:
            yield start, blocked_start - 1
        start = max(start, blocked_end + 1)
        if start > end:
            return
    if start <= end:
        yield start, end


def censor_conflicts(evidence, key, linked_id, bidirectional):
    left = find_conflicts(evidence, key, linked_id)
    right = find_conflicts(evidence, linked_id, key) if bidirectional else {}
    columns = [key, linked_id, *DATE_COLUMNS, "sec_last_filing_day"]
    retained = []
    for a, b, start, end, last_filing in evidence[columns].itertuples(index=False, name=None):
        blocked = (*left.get(a, ()), *right.get(b, ()))
        retained.extend(
            (a, b, start, end, last_filing)
            for start, end in unblocked_segments(start, end, blocked)
        )
    return pd.DataFrame(retained, columns=columns), len(left), len(right)


def consolidate_evidence(links):
    segments = []
    for (cik, permno), rows in links.groupby(["cik", "permno"], sort=False):
        spells = []
        spans = rows[[*DATE_COLUMNS, "sec_last_filing_day"]].itertuples(index=False, name=None)
        for start, end, last_filing_days in consecutive_segments(spans):
            append_segment(spells, start, end, max(last_filing_days))
        segments.extend((cik, permno, *spell) for spell in spells)
    return pd.DataFrame(segments, columns=["cik", "permno", *DATE_COLUMNS, "sec_last_filing_day"])


def build_crosswalk(filings, securities):
    filings = filings.copy()
    securities = securities.copy()
    n_filing_rows = len(filings)
    filings = filings.dropna(subset=["CIK", "FILING_DATE", "CoName", "ACC_NUM"])
    filings = filings.drop_duplicates(["CIK", "ACC_NUM", "FILING_DATE", "CoName"])
    filings["filing_day"] = day_number(pd.to_datetime(filings["FILING_DATE"]))
    filings["match_name"] = filings["CoName"].map(canonical_name)
    securities["start_day"] = day_number(pd.to_datetime(securities["start_date"]))
    securities["end_day"] = day_number(pd.to_datetime(securities["end_date"]))
    if not securities["start_day"].le(securities["end_day"]).all():
        raise ValueError("Historical identity interval ends before it begins")
    securities["match_name"] = securities["issuer_name"].fillna("").map(canonical_name)

    spells, overlapping_name_periods = name_spells(securities)
    if spells.empty:
        raise ValueError("No unambiguous historical issuer-name intervals")
    possible = filings.loc[
        filings["match_name"].isin(spells["match_name"]),
        ["CIK", "ACC_NUM", "filing_day", "match_name"],
    ]
    candidates = pd.merge_asof(
        possible.sort_values("filing_day"),
        spells.sort_values("start_day"),
        left_on="filing_day", right_on="start_day", by="match_name",
    )
    candidates = candidates.loc[candidates["filing_day"].lt(candidates["end_day"])].copy()
    candidates["permco"] = candidates["permco"].astype("int64")
    candidates = candidates.rename(columns={"CIK": "cik"})
    if candidates.empty:
        raise ValueError("No filings with a dated match and a future eligible day")
    evidence = candidates.groupby(["cik", "permco", *DATE_COLUMNS], as_index=False).agg(
        first_filing_day=("filing_day", "min"),
        sec_last_filing_day=("filing_day", "max"),
    )
    evidence["start_day"] = evidence["first_filing_day"] + 1
    issuer_links, conflicted_permcos, conflicted_ciks = censor_conflicts(
        evidence, "permco", "cik", bidirectional=True,
    )
    history = securities[["permco", "permno", *DATE_COLUMNS]].drop_duplicates()
    security_links = issuer_links.merge(history, on="permco", suffixes=("", "_security"))
    security_links["start_day"] = security_links[["start_day", "start_day_security"]].max(axis=1)
    security_links["end_day"] = security_links[["end_day", "end_day_security"]].min(axis=1)
    security_links = security_links.loc[security_links["start_day"].le(security_links["end_day"])]
    links, conflicted_permnos, _ = censor_conflicts(
        security_links, "permno", "cik", bidirectional=False,
    )
    links = consolidate_evidence(links).sort_values(["cik", "permno", "start_day", "end_day"])
    links["start_date"] = pd.to_datetime(links["start_day"], unit="D")
    links["end_date"] = pd.to_datetime(links["end_day"], unit="D")
    links["sec_last_filing"] = pd.to_datetime(links["sec_last_filing_day"], unit="D")
    report = {
        "method": "Exact normalized issuer name across dated SEC filings and CRSP PERMCO history",
        "filing_rows_loaded": n_filing_rows,
        "deduplicated_filing_name_rows": len(filings),
        "distinct_filings": int(filings.drop_duplicates(["CIK", "ACC_NUM"]).shape[0]),
        "filing_names_rejected": int(filings["match_name"].isna().sum()),
        "crsp_security_history_rows": len(securities),
        "crsp_issuers": int(securities["permco"].nunique()),
        "crsp_securities": int(securities["permno"].nunique()),
        "crsp_unambiguous_name_spells": len(spells),
        "crsp_name_collision_periods": overlapping_name_periods,
        "distinct_matched_filings_before_conflict_filter": int(
            candidates.drop_duplicates(["cik", "ACC_NUM"]).shape[0]
        ),
        "distinct_ciks_with_match_before_conflict_filter": int(candidates["cik"].nunique()),
        "conflicted_permcos": conflicted_permcos,
        "conflicted_ciks": conflicted_ciks,
        "conflicted_permnos": conflicted_permnos,
        "issuer_links_after_conflict_filter": len(issuer_links),
        "linked_permcos": int(issuer_links["permco"].nunique()),
        "linked_ciks": int(links["cik"].nunique()),
        "linked_permnos": int(links["permno"].nunique()),
        "dated_security_link_rows": len(links),
    }
    return links[["cik", "permno", "start_date", "end_date", "sec_last_filing"]], report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filings", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    args = parser.parse_args()
    filings = pd.read_parquet(args.filings, columns=["CIK", "FILING_DATE", "CoName", "ACC_NUM"])
    securities = pd.read_csv(
        args.names, usecols=["permno", "permco", "start_date", "end_date", "issuer_name"],
        dtype={"permno": "int64", "permco": "int64"},
    )
    links, report = build_crosswalk(filings, securities)
    links.to_csv(args.out, index=False, date_format="%Y-%m-%d")
    args.diagnostics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
