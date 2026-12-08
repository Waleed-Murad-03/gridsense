from app.main import create_app
from tests.contract_check import contract_problems


def test_platform_keeps_its_published_contract():
    # Compares our OpenAPI with contracts/api/platform.yaml.
    assert contract_problems("platform", create_app().openapi()) == []
