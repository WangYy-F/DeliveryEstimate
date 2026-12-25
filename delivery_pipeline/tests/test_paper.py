"""The manuscript-output helpers: macro names, number formats and table bodies."""
import pytest

from dp import paper


def test_numbers_take_letters_only_and_no_duplicates():
    n = paper.Numbers()
    n.put("Metros", 52, "run_manifest.json")
    with pytest.raises(ValueError):
        n.put("Metros", 53, "run_manifest.json")
    with pytest.raises(ValueError):
        n.put("Tracts2019", 1, "x")


def test_formats():
    assert paper.c(227896.4) == "227,896" and paper.d(0.0961, 3) == "0.096" and paper.pct(0.664) == "66"
    assert paper.short("St. Louis, MO-IL") == "St. Louis" and paper.short("New York-Newark-Jersey City, NY-NJ") == "New York"


def test_numbers_file_and_table_body(tmp_path):
    n = paper.Numbers()
    n.put("Metros", 52, "run_manifest.json")
    n.put("TransferErr", "8.8", "evaluation/transfer_leave_one_metro_out.csv")
    paper.write_numbers(n, str(tmp_path))
    text = (tmp_path / "numbers.tex").read_text()
    assert "\\newcommand{\\vMetros}{52}" in text and "\\newcommand{\\vTransferErr}{8.8}" in text
    paper._tabular(str(tmp_path / "t.tex"), "lr", ["A", "B"], [["x", 1], ["y", 2]], {0})
    body = (tmp_path / "t.tex").read_text()
    assert body.count("\\\\") == 3 and "\\addlinespace" in body and body.strip().endswith("\\end{tabular}")


def test_city_totals_take_only_the_tracts_of_the_named_counties():
    import pandas as pd
    tracts = pd.DataFrame({"year": [2021, 2021, 2021, 2019],
                           "geoid": ["36061000100", "36047000200", "34003000100", "36061000100"],
                           "residents": [1000.0, 2000.0, 4000.0, 900.0],
                           "estimate": [6000.0, 9000.0, 20000.0, 2700.0]})
    out = paper.city_totals(tracts)
    assert out.loc[2021, "tracts"] == 2 and out.loc[2021, "residents"] == 3000 and out.loc[2021, "estimate"] == 15000
    assert out.loc[2019, "tracts"] == 1 and out.loc[2019, "estimate"] == 2700
    assert set(paper.PUBLISHED_NYC_PARCELS_PER_WORKING_DAY) == {2019, 2021}
