import pytest
from fastapi.testclient import TestClient

from app.core.auth import User, current_user
from app.main import create_app


@pytest.fixture
def app():
    return create_app()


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
