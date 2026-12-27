"""A running model of another person's mind.

People rarely state what they feel or want, so the model moves on whatever
there is: tone, what was left out, what they did next, and what they said. Each
observation shifts the confidence of a reading by its strength (log-odds), old
readings fade back towards "don't know", and how often earlier readings of the
same kind turned out right decides how far the next unspoken cue is trusted.

The server does not interpret text. The agent perceives; this does the sums.
"""

from __future__ import annotations

import math
import uuid
from datetime import timedelta

from social_core import SocialDB, parse_timestamp, utc_now

from .schemas import EvidenceSource, PersonReading, ReadingEvidence, ReadingUpdate

# Likelihood ratios: how much likelier the observation is if the reading is true.
LIKELIHOOD: dict[str, dict[str, float]] = {
    "observed": {"weak": 1.5, "moderate": 2.5, "strong": 5.0},
    "person_said": {"weak": 2.0, "moderate": 6.0, "strong": 15.0},
}

# Time for a reading to lose half its weight. Being tired yesterday says little
# about today; liking short answers says a lot about next month.
HALF_LIFE: dict[str, timedelta] = {
    "feeling": timedelta(hours=6),
    "want": timedelta(days=4),
    "belief": timedelta(days=30),
    "knowledge": timedelta(days=60),
    "preference": timedelta(days=120),
}

# Never certain, so any reading can still be turned around.
MAX_LOG_ODDS = math.log(0.95 / 0.05)
# Closer to 0.5 than this, a reading no longer says anything.
FADED_BELOW = 0.05


class ReadingStore:
    def __init__(self, db: SocialDB) -> None:
        self.db = db

    def observe(
        self,
        *,
        person_id: str,
        observation: str,
        source: EvidenceSource,
        updates: list[ReadingUpdate],
    ) -> list[PersonReading]:
        if not observation.strip():
            raise ValueError("observation is required")
        now = utc_now()
        reading_ids: list[str] = []
        with self.db.transaction():
            for update in updates:
                reading = self._find(person_id, update)
                reading_id = reading.id if reading else self._create(person_id, update, now)
                reading_ids.append(reading_id)
                self._apply(reading or self.get(reading_id), observation, source, update, now)
        return [self.get(reading_id) for reading_id in dict.fromkeys(reading_ids)]

    def get(self, reading_id: str) -> PersonReading:
        row = self.db.fetchone(
            "SELECT * FROM person_readings WHERE reading_id = ?", (reading_id,)
        )
        if row is None:
            raise ValueError(f"Unknown reading_id: {reading_id}")
        return self._load(row)

    def list_for(self, person_id: str) -> list[PersonReading]:
        rows = self.db.fetchall(
            """
            SELECT * FROM person_readings WHERE person_id = ?
            ORDER BY updated_at DESC, rowid DESC
            """,
            (person_id,),
        )
        return [self._load(row) for row in rows]

    def forget(self, reading_id: str) -> None:
        self.get(reading_id)
        self.db.execute("DELETE FROM person_readings WHERE reading_id = ?", (reading_id,))

    def track_record(self, person_id: str, kind: str) -> tuple[int, int]:
        """``(right, total)`` for unspoken readings the person later spoke to."""

        right = total = 0
        for reading in self.list_for(person_id):
            if reading.kind != kind:
                continue
            answer = next(
                (item for item in reading.evidence if _is_plain_statement(item)), None
            )
            if answer is None or 0.4 < answer.confidence_before < 0.6:
                continue
            total += 1
            right += (answer.confidence_before > 0.5) == (answer.direction == "supports")
        return right, total

    def _find(self, person_id: str, update: ReadingUpdate) -> PersonReading | None:
        if update.reading_id is not None:
            reading = self.get(update.reading_id)
            if reading.person_id != person_id:
                raise ValueError(f"{update.reading_id} is about someone else")
            return reading
        return next(
            (
                item
                for item in self.list_for(person_id)
                if item.kind == update.kind and _same(item.statement, update.statement or "")
            ),
            None,
        )

    def _create(self, person_id: str, update: ReadingUpdate, now: str) -> str:
        reading_id = f"reading_{uuid.uuid4().hex[:10]}"
        self.db.execute(
            """
            INSERT INTO person_readings(
                reading_id, person_id, kind, statement, log_odds, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, 0.0, ?, ?)
            """,
            (reading_id, person_id, update.kind, (update.statement or "").strip(), now, now),
        )
        return reading_id

    def _apply(
        self,
        reading: PersonReading,
        observation: str,
        source: EvidenceSource,
        update: ReadingUpdate,
        now: str,
    ) -> None:
        # Going over the same words again is not new evidence.
        if any(_same(item.observation, observation) for item in reading.evidence):
            return

        before = _logit(reading.confidence)
        shift = math.log(LIKELIHOOD[source][update.strength])
        if source == "observed":
            right, total = self.track_record(reading.person_id, reading.kind)
            shift *= (right + 4) / (total + 4)
        sign = 1 if update.direction == "supports" else -1
        # Told plainly that we had it backwards, start over from what they said
        # instead of averaging it with our own inferences.
        plain = source == "person_said" and update.strength != "weak"
        base = 0.0 if plain and before * sign < 0 else before
        after = max(-MAX_LOG_ODDS, min(MAX_LOG_ODDS, base + sign * shift))

        self.db.execute(
            """
            INSERT INTO person_reading_evidence(
                evidence_id, reading_id, observation, source, direction, strength,
                confidence_before, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"evidence_{uuid.uuid4().hex[:10]}",
                reading.id,
                observation.strip(),
                source,
                update.direction,
                update.strength,
                reading.confidence,
                now,
            ),
        )
        self.db.execute(
            "UPDATE person_readings SET log_odds = ?, updated_at = ? WHERE reading_id = ?",
            (after, now, reading.id),
        )

    def _load(self, row) -> PersonReading:
        evidence = self.db.fetchall(
            """
            SELECT observation, source, direction, strength, confidence_before, created_at
            FROM person_reading_evidence WHERE reading_id = ? ORDER BY created_at, rowid
            """,
            (row["reading_id"],),
        )
        age = parse_timestamp(utc_now()) - parse_timestamp(row["updated_at"])
        halvings = max(age, timedelta(0)) / HALF_LIFE[row["kind"]]
        confidence = 1 / (1 + math.exp(-row["log_odds"] * 0.5**halvings))
        return PersonReading(
            id=row["reading_id"],
            person_id=row["person_id"],
            kind=row["kind"],
            statement=row["statement"],
            confidence=round(confidence, 4),
            faded=abs(confidence - 0.5) < FADED_BELOW,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            evidence=[
                ReadingEvidence(
                    observation=item["observation"],
                    source=item["source"],
                    direction=item["direction"],
                    strength=item["strength"],
                    confidence_before=item["confidence_before"],
                    ts=item["created_at"],
                )
                for item in evidence
            ],
        )


def _is_plain_statement(evidence: ReadingEvidence) -> bool:
    return evidence.source == "person_said" and evidence.strength != "weak"


def _logit(probability: float) -> float:
    return math.log(probability / (1 - probability))


def _same(left: str, right: str) -> bool:
    return _normalize(left) == _normalize(right)


def _normalize(text: str) -> str:
    return "".join(text.split()).strip("。.!！?？").casefold()
