from backend.database.repositories.result_repository import ResultRepository
from backend.database.repositories.journey_repository import JourneyRepository


def test_result_repository_without_db_does_not_fail():
    repo = ResultRepository(None)
    assert repo.available is False
    assert repo.save({"algorithm": "BFS"}) is None
    assert repo.find_recent() == []


def test_journey_repository_without_db_does_not_fail():
    repo = JourneyRepository(None)
    assert repo.available is False
    assert repo.save({"journey_id": "J001"}) is None
    assert repo.find_recent() == []