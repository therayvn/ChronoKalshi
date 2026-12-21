import contextlib
import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from chronokalshi.forecast.full_gnn_nwp import Schema, SingleRuns
from chronokalshi.ifs_archive import HOUR, KEY, TARGET, TEMP, UNITS, archive_paths, response_rows, save_rows
from chronokalshi.ifs_ingest import Job, Settings, ledger_path, open_ledger, run, weight
from chronokalshi.ifs_monitor import lead_counts
from chronokalshi.store import Lake


def payload(job, value=5, *, missing_lead=None):
    valid = pd.date_range(job.init, periods=job.hours, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    values = [value] * len(valid)
    if missing_lead is not None:
        values[missing_lead] = None
    return [dict(location_id=i, utc_offset_seconds=0,
                 hourly=dict(time=valid, **{var: values for var in job.fields}),
                 hourly_units={var: UNITS[var] for var in job.fields}) for i in range(len(job.stations))]


class IFSSingleRuns(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parent / f"ifs_test_{uuid4().hex}"
        self.lake = Lake(folder)
        self.addCleanup(shutil.rmtree, folder)
        self.init = pd.Timestamp("2026-04-03T00:00:00Z")
        self.at = self.init + 14 * HOUR
        self.points = pd.DataFrame(dict(station=[TARGET, "KLGA", "KEWR"],
                                        latitude=[40.78, 40.77, 40.69], longitude=[-73.97, -73.87, -74.17]))
        path = self.lake.root / "metadata/stations.parquet"
        path.parent.mkdir()
        self.points.to_parquet(path, index=False)
        self.points = self.points.set_index("station")
        self.config = dict(stations=dict.fromkeys(self.points.index),
                           ifs_single_runs=dict(workers=1, daily_budget=20, monthly_budget=20))

    def invoke(self, fetch, **kwargs):
        with (patch("chronokalshi.ifs_ingest.ARCHIVE_START", self.init),
              patch("chronokalshi.ifs_ingest.now", return_value=self.at),
              patch("chronokalshi.ifs_ingest.Client.fetch", side_effect=fetch),
              contextlib.redirect_stdout(io.StringIO())):
            return run(self.lake, self.config, **kwargs)

    def test_resume_starts_with_missing_temperature_and_aligns_later_phases(self):
        seen = []

        def fetch(job, points):
            seen.append(job)
            return "received", "", response_rows(payload(job), job, points, 8)

        self.assertEqual(self.invoke(fetch, max_phase=4), 0)
        self.assertFalse(ledger_path(self.lake.root).exists())
        self.assertEqual(self.invoke(fetch, apply=True, max_phase=4, max_requests=1), 0)
        self.assertEqual([(job.phase, job.stations, job.fields) for job in seen], [(1, (TARGET,), (TEMP,))])
        self.assertEqual(self.invoke(fetch, apply=True, max_phase=4), 0)
        self.assertEqual([job.phase for job in seen], [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual(seen[1].init, self.init + 6 * HOUR)
        self.assertEqual(set(seen[2].stations), {"KLGA", "KEWR"})
        self.assertEqual(seen[2].cost, weight(2, 1, 48))
        self.assertEqual(seen[4].cost, weight(1, len(seen[4].fields), 48))
        with contextlib.closing(open_ledger(self.lake.root)) as db:
            self.assertEqual(db.execute("SELECT SUM(cost) FROM attempts").fetchone()[0],
                             sum(job.cost for job in seen))
        path, = archive_paths(self.lake.root, self.init, self.at)
        rows = pd.read_parquet(path)
        self.assertFalse(rows.duplicated(KEY).any())
        self.assertEqual(len(rows.loc[rows.variable.eq(TEMP)]), 2 * 3 * 48)
        self.assertEqual(self.invoke(fetch, apply=True, max_phase=4), 0)
        self.assertEqual(len(seen), 8)

    def test_rate_limit_reservation_and_persisted_cooldown(self):
        seen = []

        def fetch(job, _):
            seen.append(job)
            return "rate_limited", ("120", "Test quota"), None

        self.assertEqual(self.invoke(fetch, apply=True, max_phase=4), 0)
        self.assertEqual(self.invoke(fetch, apply=True, max_phase=4), 0)
        self.assertEqual(len(seen), 1)
        with contextlib.closing(open_ledger(self.lake.root)) as db:
            self.assertEqual(db.execute("SELECT status, cost FROM attempts").fetchone(), ("rate_limited", 1000))
            self.assertGreaterEqual(db.execute("SELECT until FROM state").fetchone()[0], self.at.timestamp() + 120)

    def test_temperature_backfill_restricts_cycles_and_uses_remaining_quota(self):
        self.config["ifs_single_runs"].update(horizon_hours=24, cycle_hours=[0, 12], daily_budget=5)
        self.at = self.init + 20 * HOUR
        seen = []

        def fetch(job, points):
            seen.append(job)
            return "received", "", response_rows(payload(job), job, points, 8)

        self.assertEqual(self.invoke(fetch, apply=True, max_phase=2), 0)
        self.assertEqual([job.phase for job in seen], [1, 1, 2, 2])
        self.assertEqual([job.init.hour for job in seen], [0, 12, 0, 12])
        self.assertEqual([job.stations for job in seen[:2]], [(TARGET,), (TARGET,)])
        self.assertEqual(set(seen[2].stations), {"KEWR", "KLGA"})
        self.assertEqual(seen[3].stations, ("KEWR",))
        self.assertTrue(all(job.fields == (TEMP,) and job.hours == 24 for job in seen))
        path, = archive_paths(self.lake.root, self.init, self.at)
        rows = pd.read_parquet(path)
        self.assertEqual(len(rows), 5 * 24)
        self.assertEqual(set(rows.forecast_lead_hours), set(range(24)))

    def test_monthly_budget_charges_failed_attempt_before_retry(self):
        self.config["ifs_single_runs"]["monthly_budget"] = 1
        seen = []

        def fetch(job, _):
            seen.append(job)
            return "retry", "HTTP 503", None

        with patch("chronokalshi.ifs_ingest.time.sleep"):
            self.assertEqual(self.invoke(fetch, apply=True, max_phase=4), 0)
            self.assertEqual(self.invoke(fetch, apply=True, max_phase=4), 0)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].phase, 1)

    def test_monitor_counts_only_selected_cycles_and_leads(self):
        selected = pd.DatetimeIndex([self.init, self.init + 12 * HOUR])
        for hour in (0, 6, 12, 18, 24):
            job = Job(1, self.init + hour * HOUR, (TARGET,), (TEMP,), 48)
            missing = 10 if hour == 12 else None
            save_rows(self.lake.root, response_rows(payload(job, missing_lead=missing), job, self.points, 8))

        settings = Settings(horizon_hours=24, cycle_hours=(0, 12))
        counts = lead_counts(self.lake.root, self.points, settings, selected)
        self.assertEqual(counts.groupby("cycle_hour").values.sum().to_dict(), {0: 24, 12: 23})
        self.assertEqual(counts.forecast_lead_hours.max(), 23)

    def test_full_gnn_as_of_selection_keeps_newest_run_gaps(self):
        later = self.init + 6 * HOUR
        for init, value, missing in [(self.init, 4, None), (later, 9, 10)]:
            job = Job(1, init, (TARGET,), (TEMP,), 48)
            save_rows(self.lake.root, response_rows(payload(job, value, missing_lead=missing), job, self.points, 8))
        schema = Schema((TARGET,), ("ifs",), (TEMP,))
        provider = SingleRuns(self.lake.root, schema)
        frame = pd.DataFrame(dict(issue_at=[later + 8 * HOUR - pd.Timedelta(minutes=5), later + 8 * HOUR],
                                  start_at=self.init, end_at=self.init + 2 * 24 * HOUR))
        result = provider.get(frame)
        self.assertEqual(result.values.shape, (2, 1, 24, 1, 1))
        np.testing.assert_array_equal(result.values[0, 0, :, 0, 0], 4)
        self.assertEqual(result.values[1, 0, 0, 0, 0], 9)
        self.assertFalse(result.mask[1, 0, 1, 0, 0])
        self.assertEqual(result.values[1, 0, -1, 0, 0], 9)

    def test_retrospective_rows_require_explicit_replay_lag(self):
        init = pd.Timestamp("2024-03-14T00:00:00Z")
        job = Job(1, init, (TARGET,), (TEMP,), 48)
        rows = response_rows(payload(job), job, self.points, 8)
        self.assertTrue(rows.available_time_utc.isna().all())
        save_rows(self.lake.root, rows)
        frame = pd.DataFrame(dict(issue_at=[init + 8 * HOUR], start_at=init, end_at=init + 24 * HOUR))
        schema = Schema((TARGET,), ("ifs",), (TEMP,))
        self.assertFalse(SingleRuns(self.lake.root, schema).get(frame).mask.any())
        provider = SingleRuns(self.lake.root, schema, ifs_retrospective_lag_hours=8)
        self.assertTrue(provider.get(frame).mask.all())
