import pytest
from fastapi.testclient import TestClient

from app.core.auth import User, current_user
from app.main import create_app
from app.repositories.score_repository import StubScoreRepository


@pytest.fixture
def app():
    return create_app(score_repository=StubScoreRepository())


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def operator_client(app):
    app.dependency_overrides[current_user] = lambda: User(
        username="test-operator", role="operator"
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def planner_client(app):
    app.dependency_overrides[current_user] = lambda: User(
        username="test-planner", role="planner"
    )
    with TestClient(app) as test_client:
        yield test_client
