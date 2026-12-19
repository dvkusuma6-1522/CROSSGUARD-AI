from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import json, sqlite3, math, threading
from contextlib import contextmanager
from pathlib import Path
from crossguard.provenance import EvidenceProvenance, normalize_provenance

SCHEMA_VERSION=1

@dataclass(frozen=True)
class EventRecord:
    event_type: str
    pedestrian_track_id: int | None = None
    vehicle_track_id: int | None = None
    vehicle_category: str | None = None
    speed_mps: float | None = None
    eta_seconds: float | None = None
    conflict_stage: str | None = None
    late_warning: bool | None = None
    quality: dict | None = None
    calibration_provenance: str | None = None
    configuration_version: str | None = None
    video_reference: str | None = None
    source: EvidenceProvenance | str = EvidenceProvenance.OBSERVED
    timestamp_utc: str | None = None

    def __post_init__(self):
        source=normalize_provenance(self.source)
        if source is None: raise ValueError("source must be observed or simulated")
        calibration_source=normalize_provenance(self.calibration_provenance) if self.calibration_provenance is not None else None
        if self.calibration_provenance is not None and calibration_source is None:
            raise ValueError("calibration provenance is invalid")
        if calibration_source is EvidenceProvenance.SIMULATED and source is EvidenceProvenance.OBSERVED:
            raise ValueError("observed event cannot contain simulated calibration provenance")
        object.__setattr__(self,"source",source)
        for name in ("speed_mps","eta_seconds"):
            value=getattr(self,name)
            if value is not None and (not math.isfinite(value) or value<0):
                raise ValueError(f"{name} must be finite and non-negative when supplied")
        if self.timestamp_utc is not None:
            dt=datetime.fromisoformat(self.timestamp_utc.replace("Z","+00:00"))
            if dt.tzinfo is None or dt.utcoffset()!=timezone.utc.utcoffset(dt): raise ValueError("timestamp_utc must be timezone-aware UTC")

@dataclass(frozen=True)
class LogResult:
    saved: bool
    event_id: int | None
    error: str | None = None

class EventLogger:
    def __init__(self, database_path: str | Path):
        self.database_path=str(database_path)
        if self.database_path != ":memory:": Path(self.database_path).expanduser().parent.mkdir(parents=True,exist_ok=True)
        self._lock=threading.RLock()
        self._memory_connection=sqlite3.connect(":memory:",timeout=5,check_same_thread=False) if self.database_path==":memory:" else None
        self._migrate()

    @contextmanager
    def _connection(self):
        db=self._memory_connection or sqlite3.connect(self.database_path,timeout=5)
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            if self._memory_connection is None: db.close()

    @staticmethod
    def _create_events(db):
        db.execute("""CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp_utc TEXT NOT NULL, event_type TEXT NOT NULL,
            pedestrian_track_id INTEGER, vehicle_track_id INTEGER, vehicle_category TEXT,
            speed_mps REAL, eta_seconds REAL, conflict_stage TEXT, late_warning INTEGER,
            quality_json TEXT, calibration_provenance TEXT, configuration_version TEXT,
            video_reference TEXT, source TEXT NOT NULL CHECK(source IN ('observed','simulated')))
        """)
    def _migrate(self):
        with self._lock, self._connection() as db:
            tables={row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "schema_version" not in tables and "events" in tables:
                raise RuntimeError("unversioned events database cannot be upgraded safely")
            db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            row=db.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
            version=None if row is None else int(row[0])
            if version is None:
                self._create_events(db)
                db.execute("INSERT INTO schema_version(version) VALUES (?)",(SCHEMA_VERSION,))
                return
            if version>SCHEMA_VERSION: raise RuntimeError("database schema is newer than this application")
            if version==0:
                self._upgrade_v0_to_v1(db)
                db.execute("UPDATE schema_version SET version=1")
            elif version==1:
                if "events" not in tables: raise RuntimeError("schema version 1 database is missing events table")
            else:
                raise RuntimeError(f"no migration path from schema version {version}")

    def _upgrade_v0_to_v1(self,db):
        tables={row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "events" not in tables:
            self._create_events(db)
            return
        old_columns={row[1] for row in db.execute("PRAGMA table_info(events)")}
        db.execute("ALTER TABLE events RENAME TO events_schema_v0")
        self._create_events(db)
        timestamp_col="timestamp_utc" if "timestamp_utc" in old_columns else "timestamp"
        if timestamp_col not in old_columns:
            raise RuntimeError("schema v0 events table has no timestamp column; cannot migrate safely")
        common=("id","event_type","pedestrian_track_id","vehicle_track_id","vehicle_category","speed_mps","eta_seconds","conflict_stage","late_warning","quality_json","calibration_provenance","configuration_version","video_reference")
        target=[column for column in common if column in old_columns]
        expressions=list(target)
        target.extend(("timestamp_utc","source"))
        expressions.extend((timestamp_col,"CASE WHEN lower(coalesce(source,''))='simulated' THEN 'simulated' ELSE 'observed' END" if "source" in old_columns else "'observed'"))
        db.execute(f"INSERT INTO events ({','.join(target)}) SELECT {','.join(expressions)} FROM events_schema_v0")
        db.execute("DROP TABLE events_schema_v0")

    def log(self, event: EventRecord) -> LogResult:
        timestamp=event.timestamp_utc or datetime.now(timezone.utc).isoformat().replace("+00:00","Z")
        try:
            with self._lock, self._connection() as db:
                cur=db.execute("""INSERT INTO events(timestamp_utc,event_type,pedestrian_track_id,vehicle_track_id,
                    vehicle_category,speed_mps,eta_seconds,conflict_stage,late_warning,quality_json,
                    calibration_provenance,configuration_version,video_reference,source)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",(timestamp,event.event_type,event.pedestrian_track_id,
                    event.vehicle_track_id,event.vehicle_category,event.speed_mps,event.eta_seconds,event.conflict_stage,
                    None if event.late_warning is None else int(event.late_warning),
                    None if event.quality is None else json.dumps(event.quality,sort_keys=True),
                    event.calibration_provenance,event.configuration_version,event.video_reference,event.source.value))
                return LogResult(True,int(cur.lastrowid))
        except (sqlite3.Error,OSError) as exc: return LogResult(False,None,str(exc))

    def history(self, limit: int=100, *, source: str | None=None) -> list[dict]:
        if limit<1: raise ValueError("limit must be positive")
        query="SELECT * FROM events"; params=[]
        if source is not None:
            normalized=normalize_provenance(source)
            if normalized is None: raise ValueError("invalid source filter")
            query+=" WHERE source=?";params.append(normalized.value)
        query+=" ORDER BY id DESC LIMIT ?";params.append(limit)
        with self._lock, self._connection() as db:
            db.row_factory=sqlite3.Row
            rows=[dict(row) for row in db.execute(query,params)]
        for row in rows:
            row["late_warning"]=None if row["late_warning"] is None else bool(row["late_warning"])
            row["quality"]=None if row["quality_json"] is None else json.loads(row.pop("quality_json"))
            row.pop("quality_json",None)
        return rows
