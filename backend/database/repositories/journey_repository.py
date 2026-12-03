from datetime import datetime, timezone


class JourneyRepository:
    """Guarda y consulta jornadas. Si db es None, no persiste."""

    def __init__(self, db):
        self.collection = db["journeys"] if db is not None else None

    @property
    def available(self):
        return self.collection is not None

    def save(self, journey: dict):
        if not self.available:
            return None
        doc = dict(journey)
        doc["saved_at"] = datetime.now(timezone.utc)
        return str(self.collection.insert_one(doc).inserted_id)

    def find_recent(self, limit=20):
        if not self.available:
            return []
        docs = self.collection.find().sort("saved_at", -1).limit(limit)
        return [{**d, "_id": str(d["_id"])} for d in docs]