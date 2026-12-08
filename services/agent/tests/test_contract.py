from app.main import create_app
from tests.contract_check import contract_problems


def test_agent_keeps_its_published_contract():
    # Compares our OpenAPI with contracts/api/agent.yaml.
    assert contract_problems("agent", create_app().openapi()) == []
