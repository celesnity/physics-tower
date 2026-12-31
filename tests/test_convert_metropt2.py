"""The MetroPT2 converter keeps healthy, unbroken hours and writes a readable folder."""

from pathlib import Path

import numpy as np
import pytest

from examples.convert_metropt2 import main as convert
from physics_tower.logs import read_episodes

HOUR = 3600
ORIGIN = np.datetime64("2022-04-28T00:00:00")
HEADER = ("timestamp,TP2,H1,Reservoirs,Oil_temperature,Motor_current,COMP,DV_eletric,"
          "Oil_level")  # fmt: skip
CLOCK = 1  # the place of Reservoirs among the sensors
STEP, OFF = 10, 7  # seconds in a step, and how many of them the command is off


def _write(path: Path, *pieces: tuple[str, int]) -> Path:
    """Write one row per second for every ``(start, seconds)``.

    Reservoirs holds the seconds since ``ORIGIN``, so an episode tells its own time. The
    command is on in the last 3 seconds of every 10.
    """
    lines = [HEADER]
    for start, seconds in pieces:
        for t in np.datetime64(start) + np.arange(seconds):
            clock = (t - ORIGIN).astype(int)
            on = float(clock % STEP >= OFF)
            stamp = str(t).replace("T", " ")
            lines.append(f"{stamp}.000,1,2,{clock},50,4,{1 - on},{on},1")
    path.write_text("\n".join(lines) + "\n")
    return path


def _clock(folder: Path, split: str) -> np.ndarray:
    """Return the time of every observation ``(E, 721)``."""
    seconds = read_episodes(folder, split)["states"][..., CLOCK]
    return ORIGIN + seconds.astype("timedelta64[s]")


VAL = ("2022-07-20T00:00:00", 2 * HOUR + 10)  # one episode after the second failure


def test_the_folder_has_two_hour_episodes_of_ten_second_steps(tmp_path: Path) -> None:
    """Four sensors, one command, and nothing of the columns that tell the failures."""
    csv = _write(tmp_path / "raw.csv", ("2022-05-01T00:00:00", 4 * HOUR + 10), VAL)
    convert(csv, tmp_path / "out")
    train = read_episodes(tmp_path / "out", "train")
    assert train["states"].shape == (2, 721, 4)
    assert train["controls"].shape == (2, 720, 1)
    assert train["step_seconds"] == STEP
    assert train["control_names"] == ["DV_eletric"]
    assert train["state_names"] == [
        "H1", "Reservoirs", "Oil_temperature", "Motor_current"]  # fmt: skip


def test_a_sensor_is_read_before_the_command_of_its_step_acts(tmp_path: Path) -> None:
    """A sensor is the first reading of a step, a command its share of time on."""
    csv = _write(tmp_path / "raw.csv", ("2022-05-01T00:00:00", 2 * HOUR + 10), VAL)
    convert(csv, tmp_path / "out")
    steps = np.arange(721) * np.timedelta64(10, "s")
    expected = np.datetime64("2022-05-01T00:00:00") + steps
    assert (_clock(tmp_path / "out", "train")[0] == expected).all()
    np.testing.assert_allclose(
        read_episodes(tmp_path / "out", "train")["controls"], 0.3, atol=1e-6
    )


def test_a_failure_and_two_hours_around_it_are_left_out(tmp_path: Path) -> None:
    """The air leak of 4 June lasted from 10:19:24 to 14:22:39."""
    csv = _write(tmp_path / "raw.csv", ("2022-06-04T00:00:00", 24 * HOUR), VAL)
    convert(csv, tmp_path / "out")
    clock = _clock(tmp_path / "out", "train")
    before = clock < np.datetime64("2022-06-04T08:19:24")
    after = clock > np.datetime64("2022-06-04T16:22:39")
    assert (before.all(1) | after.all(1)).all()
    assert (before.all(1).sum(), after.all(1).sum()) == (4, 3)


def test_no_episode_crosses_a_gap(tmp_path: Path) -> None:
    """Three hours, a minute without data, three hours: one episode on each side."""
    csv = _write(tmp_path / "raw.csv", ("2022-05-01T00:00:00", 3 * HOUR),
                 ("2022-05-01T03:01:00", 3 * HOUR), VAL)  # fmt: skip
    convert(csv, tmp_path / "out")
    clock = _clock(tmp_path / "out", "train")
    assert clock.shape == (2, 721)
    assert (np.diff(clock, axis=1) == np.timedelta64(10, "s")).all()


def test_validation_is_the_time_after_the_second_failure(tmp_path: Path) -> None:
    """The oil leak ended on 14 July, so no episode of the two splits is close."""
    csv = _write(tmp_path / "raw.csv", ("2022-07-10T00:00:00", 2 * HOUR + 10), VAL)
    convert(csv, tmp_path / "out")
    assert (_clock(tmp_path / "out", "train") < np.datetime64("2022-07-11")).all()
    assert (_clock(tmp_path / "out", "val") > np.datetime64("2022-07-14")).all()


def test_a_file_without_a_needed_column_is_refused(tmp_path: Path) -> None:
    """The message names the missing column."""
    csv = _write(tmp_path / "raw.csv", VAL)
    csv.write_text(csv.read_text().replace("DV_eletric", "DV_electric", 1))
    with pytest.raises(ValueError, match=r"no columns \['DV_eletric'\]"):
        convert(csv, tmp_path / "out")


def test_a_recording_without_a_whole_episode_is_refused(tmp_path: Path) -> None:
    """An hour is too short for an episode of two."""
    csv = _write(tmp_path / "raw.csv", ("2022-05-01T00:00:00", HOUR), VAL)
    with pytest.raises(ValueError, match="train"):
        convert(csv, tmp_path / "out")
