import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import numpy as np
import pandas as pd

from chronokalshi.forecast.data import schedule, split_days
from chronokalshi.forecast.full_gnn_nwp import Schema
from chronokalshi.forecast.gnn_ablation import ControlledGraph
from chronokalshi.forecast.ifs_features import IFSRuns, issue_features
from chronokalshi.forecast.ifs_report import active_model, fit_ensemble
from chronokalshi.forecast.ifs_run import observation_delay


HOUR = pd.Timedelta(hours=1)
TEMP = "temperature_2m"
SCHEMA = Schema(("KNYC", "KLGA"), ("ifs",), (TEMP,))
TIMING = {"publication_lag_hours": 8, "max_run_age_hours": 36, "allow_hindcasts": False}


def run(init, value, basis="estimated", published=None, hours=48):
    init = pd.Timestamp(init, tz="UTC")
    return pd.DataFrame([{
        "initialization_time_utc": init, "station_id": station, "variable": TEMP,
        "forecast_lead_hours": i, "value": value, "availability_basis": basis,
        "available_time_utc": pd.Timestamp(published, tz="UTC") if published else pd.NaT,
    } for station in SCHEMA.stations for i in range(hours)])


class PointInTimeTest(unittest.TestCase):
    def test_local_graph_can_relay_an_indirect_station_in_two_hops(self):
        import torch

        torch.manual_seed(19)
        arch = dict(fields=1, stations=3, static=np.zeros((3, 1)), edges=np.zeros((3, 5)),
                    levels=1, graph="dynamic", future_fields=1)
        edges = torch.zeros((3, 3, 5))
        # The third station reaches the first only through the second.
        adjacency = torch.tensor([[True, True, False], [False, True, True], [False, False, True]])
        one_hop = ControlledGraph(arch, "local", edges, adjacency, hops=1)
        two_hop = ControlledGraph(arch, "local", edges, adjacency)
        two_hop.load_state_dict(one_hop.state_dict())
        hist, aux = torch.zeros(1, 4, 3, 1), torch.zeros(1, 5)
        state = torch.zeros(1, 3, 4)
        state[..., 3] = 1.
        future = torch.zeros(1, 3, 1)
        altered = future.clone()
        altered[0, 2, 0] = 10.
        with torch.inference_mode():
            torch.testing.assert_close(one_hop(hist, aux, future, state)[0],
                                       one_hop(hist, aux, altered, state)[0])
            self.assertFalse(torch.allclose(two_hop(hist, aux, future, state)[0],
                                            two_hop(hist, aux, altered, state)[0]))

    def test_only_chronos3_foundation_forecasts_enter_the_active_report(self):
        for name in ("full_gnn", "chronos3_nwp", "chronos3_network_calibrated"):
            self.assertTrue(active_model(name))
        for name in ("chronos_knyc", "chronos_network", "chronos_finetuned_lora", "chronos2_nwp", "chronos3_finetuned"):
            self.assertFalse(active_model(name))

    def test_publication_boundary_and_gaps_never_stitch(self):
        latest = run("2026-10-31 12:00", 20, hours=12)
        latest = latest.loc[~(latest.station_id.eq("KLGA") & latest.forecast_lead_hours.eq(9))]
        rows = pd.concat([run("2026-10-31", 10), latest, run("2026-11-01", 99)])
        provider = IFSRuns(rows, SCHEMA, TIMING)
        frame = schedule("2026-11-01", "2026-11-02", 60)
        chosen = frame.loc[frame.issue_at.isin(pd.to_datetime(["2026-10-31T19:00Z", "2026-10-31T20:00Z"]))]
        path = provider.get(chosen)
        np.testing.assert_equal(path.values[0, 0, :, 0, 0], np.full(24, 10.))
        np.testing.assert_equal(path.values[1, 0, :3, 0, 0], [20., 20., 20.])
        self.assertTrue(np.isnan(path.values[1, :, 3:]).all())
        self.assertTrue(np.isnan(path.values[1, 1, 0]).all())
        self.assertEqual(path.lead_hours[1, 0, 0], 9)
        self.assertEqual(pd.Timestamp(path.available_at[1, 0], tz="UTC"), chosen.issue_at.iloc[1])
        self.assertTrue(path.settlement_day[0, 9:24].all())

    def test_recorded_release_overrides_assumption_and_inits_never_regress(self):
        rows = pd.concat([run("2026-11-01", 1, "recorded", "2026-11-02 01:00"),
                          run("2026-11-01 12:00", 2, "recorded", "2026-11-01 15:00")])
        provider = IFSRuns(rows, SCHEMA, TIMING)
        times = pd.to_datetime(["2026-11-01T14:00Z", "2026-11-01T15:00Z", "2026-11-02T02:00Z",
                                "2026-11-03T00:00Z"])
        np.testing.assert_equal(provider.select(times), [-1, 1, 1, -1])

    def test_retro_run_requires_explicit_assumption_and_is_tagged(self):
        rows = run("2024-07-02", 11, "retrospective")
        frame = schedule("2024-07-02", "2024-07-03", 60).loc[lambda df: df.issue_at.dt.hour.eq(12)]
        self.assertTrue(np.isnan(IFSRuns(rows, SCHEMA, TIMING).get(frame).values).all())
        path = IFSRuns(rows, SCHEMA, TIMING | {"allow_hindcasts": True}).get(frame)
        self.assertEqual(path.availability_basis[0, 0], "retrospective")

    def test_dst_settlement_day_and_daily_reference_need_full_coverage(self):
        frame = schedule("2026-11-01", "2026-11-02", 60).assign(KNYC__temp_f=50.)
        repeats = frame.loc[frame.clock_et.eq("01:00")]
        self.assertEqual(repeats.checkpoint.nunique(), 2)
        self.assertTrue((repeats.end_at - repeats.start_at).eq(pd.Timedelta(days=1)).all())
        provider = IFSRuns(run("2026-10-31 12:00", 20, hours=23), SCHEMA, TIMING)
        audit, _ = issue_features(repeats, provider)
        self.assertTrue(audit.raw_ifs_daily.isna().all())
        self.assertTrue(audit.raw_ifs_archived_hours.notna().all())

    def test_observation_delay_and_chronological_split(self):
        frame = schedule("2026-10-30", "2026-11-05", 60)
        frame["KNYC__temp_f"] = frame.issue_at.dt.hour.astype(float)
        frame["observed_extreme"] = frame.KNYC__temp_f.where(frame.issue_at.ge(frame.start_at))
        frame["history"] = [np.arange(11)] * len(frame)
        delayed = observation_delay(frame, ("KNYC",), {
            "observation_delay_minutes": 60, "issue_minutes": 60, "context_steps": 1})
        wanted = delayed.issue_at.eq(pd.Timestamp("2026-11-01T05:00Z")) & delayed.day.eq("2026-11-01")
        self.assertEqual(delayed.loc[wanted, "KNYC__temp_f"].iat[0], 4.)
        self.assertTrue(delayed.loc[wanted, "observed_extreme"].isna().all())
        self.assertTrue((delayed.observation_cutoff_utc < delayed.issue_at).all())
        delayed["label_at"] = delayed.end_at + HOUR
        delayed["split"] = split_days(delayed, {"validation_start": "2026-11-01", "test_start": "2026-11-03"}, "2026-10-30")
        self.assertTrue(delayed.groupby("day").split.nunique().eq(1).all())
        first_val = delayed.loc[delayed.day.ge("2026-11-01"), "issue_at"].min()
        self.assertTrue(delayed.loc[delayed.split.eq("train"), "label_at"].lt(first_val).all())

    def test_ensemble_weights_use_only_validation_outcomes(self):
        rows = pd.DataFrame({
            "day": pd.date_range("2026-01-01", periods=80).strftime("%Y-%m-%d"),
            "actual": np.r_[np.full(40, 60.), np.full(40, 66.)],
            "split": ["validation"] * 40 + ["test"] * 40,
            "checkpoint": ["0/08:00"] * 80,
        })
        support = np.arange(48, 73)
        forecasts = {
            name: np.broadcast_to((support == point).astype("float32"), (len(rows), len(support)))
            for name, point in (("full_gnn", 60), ("stgnn_ifs", 66))
        }
        settings = {"outcome_min": 49, "outcome_max": 71, "blend_penalty": .1, "blend_min_days": 32}
        validation = rows.split.eq("validation")
        scratch = Path(__file__).resolve().parent / f"ifs_ensemble_test_{uuid4().hex}"
        scratch.mkdir()
        self.addCleanup(shutil.rmtree, scratch)
        first, second = scratch / "a", scratch / "b"
        fit_ensemble(first, rows, forecasts.copy(), validation, settings)
        modified = rows.assign(actual=rows.actual.where(validation, 50.))
        fit_ensemble(second, modified, forecasts.copy(), validation, settings)
        baseline = json.loads((first / "ensemble.json").read_text())
        changed = json.loads((second / "ensemble.json").read_text())
        self.assertEqual(baseline, changed)
        self.assertGreater(baseline["static"][0], baseline["static"][1])


if __name__ == "__main__":
    unittest.main()
