import json

from noshow.demo import run_demo


def test_demo_end_to_end(tmp_path):
    out = run_demo(tmp_path / "out", quiet=True)
    d = tmp_path / "out"
    for f in ["calibration.png", "frontier.png", "reminders.png", "metrics.json", "results.md",
              "overbooking_summary.csv", "reminder_policies.csv"]:
        assert (d / f).exists() and (d / f).stat().st_size > 0, f
    assert (d / "frontier.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    m = json.loads((d / "metrics.json").read_text())
    h = m["headline"]
    assert h["test_auc"] > 0.6
    assert h["test_brier"] < h["test_brier_constant_baseline"]
    assert h["utility_gain_vs_no_overbooking_pct"] > 0
    assert h["utilization_model_optimizer"] > h["utilization_no_overbooking"]
    assert h["reminders_budget8_prevented"]["top_uplift"] > h["reminders_budget8_prevented"]["random"]
    assert out["headline"] == h


def test_demo_matches_committed_outputs(tmp_path):
    out = run_demo(tmp_path / "o", quiet=True)
    from noshow.pipeline import ROOT
    committed = json.loads((ROOT / "outputs" / "metrics.json").read_text())["headline"]
    assert out["headline"] == json.loads(json.dumps(committed))
