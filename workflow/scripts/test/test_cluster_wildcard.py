"""The ``{clusters}`` wildcard and county-group transfer limits (cluster_network)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cluster_network import aggregate_county_itls, parse_clusters_wildcard

ALL = {"onwind", "solar", "CCGT", "coal", "nuclear"}
CONV = {"CCGT", "coal", "nuclear"}


def _parse(wc, exclude=()):
    return parse_clusters_wildcard(wc, ALL, CONV, ALL - set(exclude), n_buses=500)


@pytest.mark.fast
@pytest.mark.parametrize("wc", ["33", "33m"])
def test_plain_and_m_aggregate_conventional_only(wc):
    n, agg, keep = _parse(wc)
    assert n == 33
    assert agg == CONV
    assert keep == {"onwind", "solar"}


@pytest.mark.fast
def test_s_aggregates_every_carrier():
    n, agg, keep = _parse("33s")
    assert (n, agg, keep) == (33, ALL, set())


@pytest.mark.fast
def test_a_aggregates_nothing():
    n, agg, keep = _parse("33a")
    assert (n, agg, keep) == (33, set(), ALL)


@pytest.mark.fast
def test_c_aggregates_all_but_conventional():
    n, agg, keep = _parse("33c")
    assert n == 33
    assert agg == {"onwind", "solar"}
    assert keep == CONV


@pytest.mark.fast
def test_all_keeps_every_bus():
    n, agg, keep = _parse("all")
    assert (n, agg, keep) == (500, ALL, set())


@pytest.mark.fast
def test_exclude_carriers_are_never_aggregated():
    _, agg, keep = _parse("33s", exclude={"nuclear"})
    assert "nuclear" not in agg and "nuclear" in keep


@pytest.mark.fast
def test_unknown_suffix_rejected():
    with pytest.raises(ValueError):
        _parse("33x")


@pytest.mark.fast
def test_aggregate_county_itls_sums_within_zone_and_scales_across():
    # counties a, b -> node A (zone z1); c -> B (z1); d, e -> C (z2)
    groups = pd.Series({"a": "A", "b": "A", "c": "B", "d": "C", "e": "C"})
    zones = pd.Series({"A": "z1", "B": "z1", "C": "z2"})
    itls = pd.DataFrame(
        [("a", "c", 100, 10), ("c", "b", 20, 200), ("a", "b", 999, 999), ("c", "d", 300, 40), ("e", "c", 60, 500)],
        columns=["r", "rr", "mw_f0", "mw_r0"],
    ).assign(interface=lambda d: d.r + "||" + d.rr)
    cost = pd.DataFrame(
        [("a", "c", 10, 1000), ("b", "c", 30, 3000), ("a", "b", 1, 1), ("c", "d", 50, 5000), ("c", "e", 50, 5000)],
        columns=["r", "rr", "length_miles", "USD2004perMW"],
    )
    zone_itls = pd.DataFrame([("z1", "z2", 400, 50)], columns=["r", "rr", "mw_f0", "mw_r0"])

    out, out_cost = aggregate_county_itls(itls, cost, groups, zone_itls, zones)
    out = out.set_index("interface")

    # a||b is internal to A and disappears
    assert set(out.index) == {"A||B", "B||C"}
    # Inside a zone: plain sum, with c||b flipped so that A -> B reads 100 + 200
    assert out.loc["A||B", ["mw_f0", "mw_r0"]].tolist() == [300, 30]
    # Across zones: B -> C sums to 800 and is scaled to 400; C -> B sums to 100 and is scaled to 50
    assert out.loc["B||C", ["mw_f0", "mw_r0"]].tolist() == [400, 50]
    # Capacity-weighted length: (10*110 + 30*220) / 330
    assert out_cost.set_index("r").length_miles["A"] == pytest.approx(7700 / 330)


@pytest.mark.fast
def test_aggregate_county_itls_never_scales_up():
    groups = pd.Series({"a": "A", "b": "B"})
    itls = pd.DataFrame([("a", "b", 10, 10, "a||b")], columns=["r", "rr", "mw_f0", "mw_r0", "interface"])
    cost = pd.DataFrame([("a", "b", 1, 1)], columns=["r", "rr", "length_miles", "USD2004perMW"])
    zone_itls = pd.DataFrame([("z1", "z2", 500, 500)], columns=["r", "rr", "mw_f0", "mw_r0"])
    out, _ = aggregate_county_itls(itls, cost, groups, zone_itls, pd.Series({"A": "z1", "B": "z2"}))
    assert out.loc[0, ["mw_f0", "mw_r0"]].tolist() == [10, 10]
