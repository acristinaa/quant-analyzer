import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from qia.evaluation.latency import Timings
from qia.runtime import Target

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id              INTEGER PRIMARY KEY,
    started_at          TEXT    NOT NULL,
    git_commit          TEXT    NOT NULL,
    seed                INTEGER NOT NULL,
    cpu_model           TEXT    NOT NULL,
    physical_cores      INTEGER NOT NULL,
    gpu_model           TEXT,
    torch_version       TEXT    NOT NULL,
    onnxruntime_version TEXT    NOT NULL,
    tensorrt_version    TEXT
);

CREATE TABLE IF NOT EXISTS measurements (
    measurement_id   INTEGER PRIMARY KEY,
    run_id           INTEGER NOT NULL REFERENCES runs (run_id),
    model            TEXT    NOT NULL,
    config           TEXT    NOT NULL,
    target           TEXT    NOT NULL CHECK (target IN ('cpu', 'gpu')),
    repeat_idx       INTEGER NOT NULL,
    status           TEXT    NOT NULL CHECK (status IN ('ok', 'invalid', 'skipped')),
    reason           TEXT,
    accuracy         REAL,
    size_bytes       INTEGER,
    latency_p50_ms   REAL,
    latency_p95_ms   REAL,
    throughput_batch INTEGER,
    throughput_ips   REAL,
    UNIQUE (run_id, model, config, target, repeat_idx)
);

CREATE TABLE IF NOT EXISTS raw_timings (
    measurement_id INTEGER NOT NULL REFERENCES measurements (measurement_id),
    kind           TEXT    NOT NULL CHECK (kind IN ('latency', 'throughput')),
    iteration      INTEGER NOT NULL,
    ms             REAL    NOT NULL,
    PRIMARY KEY (measurement_id, kind, iteration)
);

-- one byte per test image in test set order: 1 if it was classified correctly, 0 if not
CREATE TABLE IF NOT EXISTS predictions (
    measurement_id INTEGER PRIMARY KEY REFERENCES measurements (measurement_id),
    correct        BLOB    NOT NULL
);
"""


@dataclass(frozen=True)
class RunInfo:
    """the code, machine and libraries a benchmark run was produced with (FR8)"""

    git_commit: str
    seed: int
    cpu_model: str
    physical_cores: int
    gpu_model: str | None
    torch_version: str
    onnxruntime_version: str
    tensorrt_version: str | None


@dataclass(frozen=True)
class Measurement:
    """one model, configuration and target, measured once (one repeat)"""

    model: str
    config: str
    target: Target
    repeat_idx: int
    accuracy: float
    size_bytes: int
    latency: Timings
    throughput: Timings
    throughput_batch: int
    # set when a validity check in docs/PROTOCOL.md failed, the numbers are kept regardless
    invalid_reason: str | None = None
    # whether each test image was classified correctly, in test set order
    correct: tuple[bool, ...] | None = None


@dataclass(frozen=True)
class Skip:
    """a model, configuration and target that was not measured, and why (FR6)"""

    model: str
    config: str
    target: Target
    reason: str


class ResultStore:
    """benchmark results in one sqlite file"""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def start_run(self, info: RunInfo) -> int:
        """record the context of a new run and return its id"""
        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        with self._db:
            cursor = self._db.execute(
                """INSERT INTO runs (started_at, git_commit, seed, cpu_model, physical_cores,
                       gpu_model, torch_version, onnxruntime_version, tensorrt_version)
                   VALUES (:started_at, :git_commit, :seed, :cpu_model, :physical_cores,
                       :gpu_model, :torch_version, :onnxruntime_version, :tensorrt_version)""",
                {**asdict(info), "started_at": started_at},
            )
        return _row_id(cursor)

    def record(self, run_id: int, m: Measurement) -> int:
        """store one measurement with everything behind it, in one transaction"""
        with self._db:
            cursor = self._db.execute(
                """INSERT INTO measurements (run_id, model, config, target, repeat_idx, status,
                       reason, accuracy, size_bytes, latency_p50_ms, latency_p95_ms,
                       throughput_batch, throughput_ips)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    m.model,
                    m.config,
                    m.target,
                    m.repeat_idx,
                    "ok" if m.invalid_reason is None else "invalid",
                    m.invalid_reason,
                    m.accuracy,
                    m.size_bytes,
                    m.latency.p50_ms,
                    m.latency.p95_ms,
                    m.throughput_batch,
                    m.throughput.throughput(m.throughput_batch),
                ),
            )
            measurement_id = _row_id(cursor)
            self._db.executemany(
                "INSERT INTO raw_timings (measurement_id, kind, iteration, ms) VALUES (?, ?, ?, ?)",
                [
                    (measurement_id, kind, iteration, ms)
                    for kind, timings in (("latency", m.latency), ("throughput", m.throughput))
                    for iteration, ms in enumerate(timings.raw_ms)
                ],
            )
            if m.correct is not None:
                self._db.execute(
                    "INSERT INTO predictions (measurement_id, correct) VALUES (?, ?)",
                    (measurement_id, bytes(m.correct)),
                )
        return measurement_id

    def record_skip(self, run_id: int, skip: Skip) -> None:
        """record that a model, configuration and target was not measured"""
        with self._db:
            self._db.execute(
                """INSERT INTO measurements (run_id, model, config, target, repeat_idx, status,
                       reason)
                   VALUES (?, ?, ?, ?, 0, 'skipped', ?)""",
                (run_id, skip.model, skip.config, skip.target, skip.reason),
            )

    def invalidate_inconsistent_repeats(self, run_id: int) -> int:
        """mark results invalid where accuracy differs across repeats, return how many"""
        # inference on fixed inputs is deterministic, so differing accuracy means a bug
        # (validity check 2 in docs/PROTOCOL.md)
        with self._db:
            cursor = self._db.execute(
                """UPDATE measurements
                   SET status = 'invalid', reason = 'accuracy differs across repeats'
                   WHERE run_id = :run_id AND status = 'ok'
                     AND (model, config, target) IN (
                         SELECT model, config, target FROM measurements
                         WHERE run_id = :run_id AND status != 'skipped'
                         GROUP BY model, config, target
                         HAVING COUNT(DISTINCT accuracy) > 1)""",
                {"run_id": run_id},
            )
        return cursor.rowcount

    def latest_run_id(self) -> int:
        """id of the most recent run"""
        (run_id,) = self._db.execute("SELECT MAX(run_id) FROM runs").fetchone()
        if run_id is None:
            msg = "the database contains no runs"
            raise ValueError(msg)
        return int(run_id)

    def measurements(self, run_id: int) -> list[Measurement]:
        """every measured (not skipped) result of a run with its raw data, in recorded order"""
        rows = self._db.execute(
            """SELECT measurement_id, model, config, target, repeat_idx, reason, accuracy,
                   size_bytes, throughput_batch
               FROM measurements
               WHERE run_id = ? AND status != 'skipped'
               ORDER BY measurement_id""",
            (run_id,),
        ).fetchall()
        return [
            Measurement(
                model=model,
                config=config,
                target=target,
                repeat_idx=repeat_idx,
                accuracy=accuracy,
                size_bytes=size_bytes,
                latency=self._timings(measurement_id, "latency"),
                throughput=self._timings(measurement_id, "throughput"),
                throughput_batch=throughput_batch,
                invalid_reason=reason,
                correct=self._correct(measurement_id),
            )
            for (
                measurement_id,
                model,
                config,
                target,
                repeat_idx,
                reason,
                accuracy,
                size_bytes,
                throughput_batch,
            ) in rows
        ]

    def correctness(self, run_id: int) -> dict[tuple[str, str, Target], tuple[bool, ...]]:
        """per valid model, configuration and target: whether each test image was correct"""
        # latest repeat first, so the first repeat is the one left in the result
        rows = self._db.execute(
            """SELECT model, config, target, correct
               FROM measurements JOIN predictions USING (measurement_id)
               WHERE run_id = ? AND status = 'ok'
               ORDER BY repeat_idx DESC""",
            (run_id,),
        ).fetchall()
        return {
            (model, config, target): tuple(bool(byte) for byte in correct)
            for model, config, target, correct in rows
        }

    def skips(self, run_id: int) -> list[Skip]:
        """every skipped model, configuration and target of a run"""
        rows = self._db.execute(
            """SELECT model, config, target, reason FROM measurements
               WHERE run_id = ? AND status = 'skipped'
               ORDER BY measurement_id""",
            (run_id,),
        ).fetchall()
        return [Skip(*row) for row in rows]

    def _timings(self, measurement_id: int, kind: str) -> Timings:
        rows = self._db.execute(
            """SELECT ms FROM raw_timings
               WHERE measurement_id = ? AND kind = ?
               ORDER BY iteration""",
            (measurement_id, kind),
        ).fetchall()
        return Timings(tuple(ms for (ms,) in rows))

    def _correct(self, measurement_id: int) -> tuple[bool, ...] | None:
        row = self._db.execute(
            "SELECT correct FROM predictions WHERE measurement_id = ?", (measurement_id,)
        ).fetchone()
        return None if row is None else tuple(bool(byte) for byte in row[0])


def _row_id(cursor: sqlite3.Cursor) -> int:
    if cursor.lastrowid is None:
        msg = "SQLite did not return the id of the inserted row"
        raise RuntimeError(msg)
    return cursor.lastrowid
