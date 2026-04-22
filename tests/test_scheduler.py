# ============================================================================
# URRIS v3.5 — Tests for Job Scheduler
# ============================================================================

import pytest
from apscheduler.schedulers.background import BackgroundScheduler

from src.batch.scheduler import (
    list_jobs,
    run_once,
    job_drift_report,
    job_batch_scoring,
    job_retrain,
)


def _build_test_scheduler():
    """Build scheduler using BackgroundScheduler for testability."""
    scheduler = BackgroundScheduler(timezone="UTC")

    scheduler.add_job(
        job_drift_report, trigger="cron", hour=2, minute=0,
        id="drift_report", name="Daily Drift Report",
        misfire_grace_time=3600, coalesce=True, max_instances=1,
    )
    scheduler.add_job(
        job_batch_scoring, trigger="cron", hour=3, minute=0,
        id="batch_scoring", name="Daily Batch Scoring",
        misfire_grace_time=3600, coalesce=True, max_instances=1,
    )
    scheduler.add_job(
        job_retrain, trigger="cron", day_of_week="sun", hour=4, minute=0,
        id="weekly_retrain", name="Weekly Retraining",
        misfire_grace_time=7200, coalesce=True, max_instances=1,
    )
    return scheduler


# ═══════════════════════════════════════════════════════════════════════════
# SCHEDULER CREATION TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestSchedulerSetup:

    def test_creates_scheduler(self):
        scheduler = _build_test_scheduler()
        assert scheduler is not None

    def test_has_three_jobs(self):
        scheduler = _build_test_scheduler()
        jobs = scheduler.get_jobs()
        assert len(jobs) == 3

    def test_job_ids(self):
        scheduler = _build_test_scheduler()
        job_ids = {j.id for j in scheduler.get_jobs()}
        assert "drift_report" in job_ids
        assert "batch_scoring" in job_ids
        assert "weekly_retrain" in job_ids

    def test_starts_and_stops(self):
        scheduler = _build_test_scheduler()
        scheduler.start()
        assert scheduler.running
        scheduler.shutdown(wait=False)


# ═══════════════════════════════════════════════════════════════════════════
# LIST JOBS TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestListJobs:

    def test_returns_list(self):
        scheduler = _build_test_scheduler()
        scheduler.start()
        jobs = list_jobs(scheduler)
        assert isinstance(jobs, list)
        assert len(jobs) == 3
        scheduler.shutdown(wait=False)

    def test_job_dict_keys(self):
        scheduler = _build_test_scheduler()
        scheduler.start()
        jobs = list_jobs(scheduler)
        for job in jobs:
            assert "id" in job
            assert "name" in job
            assert "next_run" in job
            assert "trigger" in job
        scheduler.shutdown(wait=False)


# ═══════════════════════════════════════════════════════════════════════════
# JOB RESILIENCE TESTS (must not crash scheduler)
# ═══════════════════════════════════════════════════════════════════════════

class TestJobResilience:

    def test_drift_job_no_crash(self):
        """Drift job catches all exceptions, never crashes."""
        try:
            job_drift_report()
        except SystemExit:
            pytest.fail("Job must not call sys.exit")

    def test_batch_job_no_crash(self):
        """Batch job catches all exceptions, never crashes."""
        try:
            job_batch_scoring()
        except SystemExit:
            pytest.fail("Job must not call sys.exit")

    def test_retrain_job_no_crash(self):
        """Retrain job catches all exceptions, never crashes."""
        try:
            job_retrain()
        except SystemExit:
            pytest.fail("Job must not call sys.exit")


# ═══════════════════════════════════════════════════════════════════════════
# ONE-SHOT RUNNER TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestRunOnce:

    def test_unknown_job_no_crash(self):
        run_once("nonexistent")

    def test_valid_job_names(self):
        for name in ["drift", "batch", "retrain"]:
            try:
                run_once(name)
            except SystemExit:
                pytest.fail(f"run_once('{name}') must not exit")
