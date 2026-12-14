# -*- coding: utf-8 -*-
"""Record accounting for the main retained-match table (Table S2-1).

Every combination of reviewed pair, evaluated method and retained count must
occupy exactly one archived state. The expected count is the product of the
three factors. A run that produced no prediction and a run whose fit failed are
both results and are recorded, not dropped: an empty array returned from a
try/except is a protocol violation, and this script would expose it as a
shortfall between the expected and archived counts.

States are read from the status column of the per-pair record.

Outputs
    results/routeA_v3/failure_accounting.csv
"""
import collections
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, DRAFT  # noqa: E402

PER_PAIR = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")
OUT = os.path.join(RESULTS, "routeA_v3", "failure_accounting.csv")
ARCHIVE = os.path.join(DRAFT, "supporting_data", "results", "routeA_v3",
                       "failure_accounting.csv")


def main():
    rows = list(csv.DictReader(open(PER_PAIR, encoding="utf-8")))
    n_pairs = len({r["pair_index"] for r in rows})
    n_methods = len({r["method"] for r in rows})
    n_counts = len({r["K"] for r in rows})
    expected = n_pairs * n_methods * n_counts

    status = collections.Counter(r["status"] for r in rows)
    archived = len(rows)
    ok = status.get("ok", 0)
    no_output = status.get("no_prediction", 0)
    fit_failure = status.get("fit_failure", 0)
    absent = expected - archived
    other = archived - ok - no_output - fit_failure

    table = [
        ("expected_runs", "Expected runs", expected,
         "%d pairs x %d methods x %d counts" % (n_pairs, n_methods, n_counts)),
        ("archived_records", "Archived records", archived,
         "No duplicate pair-method-count key"),
        ("scored_ok", "Scored ok", ok, "Reference and predictions usable"),
        ("no_output", "No output", no_output,
         "Empty prediction with a reference, scored zero"),
        ("fit_failure", "Fit failure", fit_failure,
         "Point score kept, geometric score zero"),
        ("unfinished_or_absent", "Unfinished or absent", absent,
         "Expected combinations without an archived row"),
    ]
    if other:
        table.insert(-1, ("other_states", "Other recorded states", other,
                          "Recorded under a state outside the three above"))

    for path in (OUT, ARCHIVE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["quantity", "label", "count", "meaning"])
            w.writerows(table)

    print("pairs %d  methods %d  counts %d  expected %d  archived %d"
          % (n_pairs, n_methods, n_counts, expected, archived))
    for _, label, count, _ in table:
        print("  %-22s %7d" % (label, count))
    assert expected == archived, "expected and archived counts differ"
    assert absent == 0, "missing records present"
    assert other == 0, "unclassified states present"
    print("wrote", OUT)
    print("wrote", ARCHIVE)


if __name__ == "__main__":
    main()
