"""Guesses about another person's mind, held so that they can turn out wrong.

Nothing here infers anything. The agent states a guess, and the store enforces
what keeps it a guess: it needs a basis, a rival reading and a condition under
which it fails; only the person's own words confirm it; and it goes out of date.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from social_core import SocialDB, parse_timestamp, utc_now

from .schemas import (
    CheckSource,
    CheckVerdict,
    HypothesisCheck,
    HypothesisKind,
    PersonHypothesis,
)

# How long a guess, or its confirmation, says anything about the person now.
# Being tired yesterday is not being tired today.
CURRENT_FOR: dict[str, timedelta] = {
    "feeling": timedelta(hours=12),
    "want": timedelta(days=7),
    "belief": timedelta(days=30),
    "knowledge": timedelta(days=30),
    "preference": timedelta(days=90),
}


class HypothesisStore:
    def __init__(self, db: SocialDB) -> None:
        self.db = db

    def record(
        self,
        *,
        person_id: str,
        kind: HypothesisKind,
        statement: str,
        basis: str,
        alternative: str,
        wrong_if: str,
        revises_id: str | None = None,
    ) -> PersonHypothesis:
        fields = {
            "statement": statement,
            "basis": basis,
            "alternative": alternative,
            "wrong_if": wrong_if,
        }
        for name, value in fields.items():
            if not value.strip():
                raise ValueError(f"{name} is required")
        if _same(statement, alternative):
            raise ValueError("alternative must be a different reading, not the statement again")
        if revises_id is not None and self.get(revises_id).person_id != person_id:
            raise ValueError(f"{revises_id} is about someone else")

        for existing in self.list_for(person_id):
            if not (existing.current and _same(existing.statement, statement)):
                continue
            if existing.status != "refuted":
                return existing
            if _denied_by_person(existing):
                raise ValueError(
                    f"They already said this is wrong ({existing.id}). If they have since "
                    "said otherwise, check that hypothesis with their words"
                )

        hypothesis_id = f"hyp_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        with self.db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO person_hypotheses(
                    hypothesis_id, person_id, kind, statement, basis, alternative,
                    wrong_if, status, revises_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)
                """,
                (
                    hypothesis_id,
                    person_id,
                    kind,
                    statement.strip(),
                    basis.strip(),
                    alternative.strip(),
                    wrong_if.strip(),
                    revises_id,
                    now,
                    now,
                ),
            )
        return self.get(hypothesis_id)

    def check(
        self,
        *,
        hypothesis_id: str,
        observation: str,
        verdict: CheckVerdict,
        source: CheckSource,
    ) -> PersonHypothesis:
        hypothesis = self.get(hypothesis_id)
        if not observation.strip():
            raise ValueError("observation is required")
        if _same(observation, hypothesis.basis):
            raise ValueError("The basis of a guess cannot also be its check; use something new")

        # Interpreted behaviour can only drop an open guess. It never confirms or
        # prolongs one, and never overrides what the person said themselves.
        status = None
        if source == "person_said" and verdict != "unclear":
            status = "confirmed" if verdict == "supports" else "refuted"
        elif verdict == "contradicts" and hypothesis.status == "open":
            status = "refuted"
        now = utc_now()
        with self.db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO person_hypothesis_checks(
                    check_id, hypothesis_id, observation, verdict, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"hypcheck_{uuid.uuid4().hex[:10]}",
                    hypothesis_id,
                    observation.strip(),
                    verdict,
                    source,
                    now,
                ),
            )
            if status is not None:
                connection.execute(
                    """
                    UPDATE person_hypotheses SET status = ?, updated_at = ?
                    WHERE hypothesis_id = ?
                    """,
                    (status, now, hypothesis_id),
                )
        return self.get(hypothesis_id)

    def get(self, hypothesis_id: str) -> PersonHypothesis:
        row = self.db.fetchone(
            "SELECT * FROM person_hypotheses WHERE hypothesis_id = ?", (hypothesis_id,)
        )
        if row is None:
            raise ValueError(f"Unknown hypothesis_id: {hypothesis_id}")
        return self._load(row)

    def list_for(self, person_id: str) -> list[PersonHypothesis]:
        rows = self.db.fetchall(
            """
            SELECT * FROM person_hypotheses WHERE person_id = ?
            ORDER BY updated_at DESC, rowid DESC
            """,
            (person_id,),
        )
        return [self._load(row) for row in rows]

    def forget(self, hypothesis_id: str) -> None:
        self.get(hypothesis_id)
        self.db.execute(
            "DELETE FROM person_hypotheses WHERE hypothesis_id = ?", (hypothesis_id,)
        )

    def _load(self, row) -> PersonHypothesis:
        checks = self.db.fetchall(
            """
            SELECT observation, verdict, source, created_at FROM person_hypothesis_checks
            WHERE hypothesis_id = ? ORDER BY created_at, rowid
            """,
            (row["hypothesis_id"],),
        )
        age = parse_timestamp(utc_now()) - parse_timestamp(row["updated_at"])
        return PersonHypothesis(
            id=row["hypothesis_id"],
            person_id=row["person_id"],
            kind=row["kind"],
            statement=row["statement"],
            basis=row["basis"],
            alternative=row["alternative"],
            wrong_if=row["wrong_if"],
            status=row["status"],
            current=age <= CURRENT_FOR[row["kind"]],
            revises_id=row["revises_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            checks=[
                HypothesisCheck(
                    observation=check["observation"],
                    verdict=check["verdict"],
                    source=check["source"],
                    ts=check["created_at"],
                )
                for check in checks
            ],
        )


def _denied_by_person(hypothesis: PersonHypothesis) -> bool:
    said = [
        check.verdict
        for check in hypothesis.checks
        if check.source == "person_said" and check.verdict != "unclear"
    ]
    return bool(said) and said[-1] == "contradicts"


def _same(left: str, right: str) -> bool:
    return _normalize(left) == _normalize(right)


def _normalize(text: str) -> str:
    return "".join(text.split()).strip("。.!！?？").casefold()
