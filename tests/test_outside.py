import io
import json

import numpy as np
import pytest

from simforge import analyze_prices, buildings, dataset, run
from simforge.outside import city_page, city_text, metres


@pytest.mark.parametrize("text, value", [
    ("56", 56), ("56 m", 56), ("56.5m", 56.5), ("100 ft", 30.48), ("12'6\"", 3.81),
    ("12,5", 12.5), ("tall", None), (None, None)])
def test_heights(text, value):
    assert metres(text) == value


@pytest.fixture
def maps(monkeypatch, tmp_path):
    """Stands in for the two map servers, in their documented reply formats."""
    square = [{"lat": 17.3616 + a, "lon": 78.4747 + b} for a, b in
              ((0, 0), (0, 1e-4), (1e-4, 1e-4), (1e-4, 0), (0, 0))]
    replies = {"search": [{"lat": "17.3616", "lon": "78.4747", "display_name": "Charminar </script>"}],
               "interpreter": {"elements": [
                   {"type": "way", "tags": {"building": "yes", "building:levels": "3"},
                    "geometry": square},
                   {"type": "way", "tags": {"building": "yes", "name": "Tall", "height": "56 m"},
                    "geometry": square},
                   {"type": "relation", "tags": {"building": "yes"},
                    "members": [{"role": "outer", "geometry": square},
                                {"role": "inner", "geometry": square}]},
                   {"type": "node", "lat": 17.362, "lon": 78.475,
                    "tags": {"man_made": "tower", "height": "100 ft"}}]}}
    asked = []

    def urlopen(request, timeout):
        asked.append(request)
        assert request.get_header("User-agent").startswith("SimForge")
        kind = "search" if "/search?" in request.full_url else "interpreter"
        return io.BytesIO(json.dumps(replies[kind]).encode())
    monkeypatch.setenv("SIMFORGE_HOME", str(tmp_path))
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return asked


def test_buildings(maps):
    city = buildings("Charminar", 200)
    assert [(b["height_m"], b["height_source"]) for b in city["buildings"]] == [
        (56, "measured"), (30.48, "measured"), (pytest.approx(9.6), "from floors"),
        (None, "unknown")]
    assert city["buildings"][0]["outline"][2] == pytest.approx((10.6, 11.1), abs=0.1)
    assert "56.0 m  Tall" in city_text(city) and "OpenStreetMap" in city_text(city)
    assert city_page(city).count("</script>") == 2  # map text cannot break out of the page
    buildings("Charminar", 200)
    assert len(maps) == 2  # the second time comes from the cache
    with pytest.raises(ValueError):
        buildings((17, 78), 50000)


def test_dataset_from_a_file(tmp_path):
    file = tmp_path / "a.csv"
    file.write_text("day,price,note\n1,10.5,x\n2,,y\n", "utf-8")
    table = dataset(str(file))
    assert table["price"][0] == 10.5 and np.isnan(table["price"][1])
    assert table["note"] == ["x", "y"]
    with pytest.raises(ValueError):
        dataset("http://example.com/a.csv")


def test_price_risk():
    rng = np.random.default_rng(3)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 20000)))
    risk = analyze_prices(prices)
    assert risk["volatility_percent_per_year"] == pytest.approx(0.01 * 252**0.5 * 100, rel=0.02)
    assert risk["bad_period_loss_percent_(1_in_20)"] == pytest.approx(1.63, abs=0.05)
    falls = np.r_[np.linspace(100, 200, 40), np.linspace(200, 150, 40)]
    assert analyze_prices(falls)["largest_fall_from_peak_percent"] == pytest.approx(25)


def test_option_price():
    # Textbook case: price 100, strike 100, 5% interest, 20% volatility, one year.
    found = run("option_price")[1].summary
    assert found["black_scholes_value"] == pytest.approx(10.4506, abs=1e-4)
    assert all(run("option_price", {"seed": s, "paths": 20000})[1].passed for s in range(20))
