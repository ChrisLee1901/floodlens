import json

import pytest
import session
from session import STOP, Session, find

HOUR = 3600


class Clock:
    """Fake monotonic clock; its zero is arbitrary, as on a real machine."""

    def __init__(self):
        self.now = 5000.0

    def __call__(self):
        return self.now


def train(folder, clock, epoch_hours, total, elapsed0=0.0):
    """One fake Kaggle session: resumes from the checkpoint in `folder`, returns what it ran."""
    path = folder / "checkpoint.json"
    start = json.loads(path.read_text())["epoch"] if path.exists() else 0
    ran = []

    def step(epoch):
        clock.now += epoch_hours * HOUR
        ran.append(epoch)
        path.write_text(json.dumps({"epoch": epoch + 1}))

    s = Session(folder, "train", clock=clock, elapsed0=elapsed0)
    return s.run_epochs(start, total, step), ran, s


def progress(folder):
    return json.loads((folder / "progress.json").read_text())


def test_stops_cleanly_before_11h30_and_the_next_session_resumes_at_the_right_epoch(tmp_path):
    clock = Clock()
    done, ran, s = train(tmp_path, clock, epoch_hours=2, total=8)
    assert not done and ran == [0, 1, 2, 3, 4]  # a sixth 2 h epoch would end at 12 h
    assert s.elapsed() <= STOP
    assert json.loads((tmp_path / "checkpoint.json").read_text()) == {"epoch": 5}
    p = progress(tmp_path)
    assert (p["job"], p["finished"], p["epoch"]) == ("train", False, 5)

    clock.now += 3 * HOUR  # the second session starts later, with its own 11h30
    done, ran, _ = train(tmp_path, clock, epoch_hours=2, total=8)
    assert done and ran == [5, 6, 7]
    p = progress(tmp_path)
    assert (p["finished"], p["epoch"]) == (True, 8)


def test_time_spent_before_the_training_counts(tmp_path):
    done, ran, _ = train(tmp_path, Clock(), epoch_hours=2, total=8, elapsed0=6 * HOUR)
    assert not done and ran == [0, 1]


def test_progress_is_on_disk_after_every_epoch(tmp_path):
    s = Session(tmp_path, "train", clock=Clock(), elapsed0=0)

    def step(epoch):
        if epoch == 2:
            assert progress(tmp_path)["epoch"] == 2
            raise RuntimeError("the machine died")

    with pytest.raises(RuntimeError):
        s.run_epochs(0, 5, step)
    assert not progress(tmp_path)["finished"]


def test_a_finished_run_has_nothing_left_to_do(tmp_path):
    done, ran, _ = train(tmp_path, Clock(), epoch_hours=1, total=0)
    assert done and ran == [] and progress(tmp_path)["finished"]


def test_find_picks_the_folder_by_job_wherever_kaggle_mounts_it(tmp_path):
    for sub, job in (("a/floodlens-data", "data"), ("notebooks/me/floodlens-train-a", "train")):
        (tmp_path / sub).mkdir(parents=True)
        Session(tmp_path / sub, job, clock=Clock(), elapsed0=0).write(finished=True)
    assert find("train", tmp_path) == tmp_path / "notebooks/me/floodlens-train-a"
    assert find("sweep", tmp_path) is None


def test_session_age_falls_back_without_ps(monkeypatch):
    monkeypatch.setattr(session.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert session.session_age() == 300
