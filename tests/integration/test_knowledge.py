"""Knowledge scenario (owner: Lorenzo).

Brief 9.1: "a cited knowledge answer and a refusal".
Needs a published index: docker compose run --rm knowledge python -m knowledge.ingest
"""

from conftest import URLS


def ask(client, question: str) -> dict:
    response = client.post(f"{URLS['knowledge']}/api/v1/ask", json={"question": question})
    assert response.status_code == 200, response.text
    return response.json()


def test_cited_answer_and_refusal(engineer):
    # A question SOP-06 answers: grounded, with citations to a document and page.
    answer = ask(engineer, "How much notice must consumers get before a planned maintenance outage?")
    assert answer["refused"] is False
    assert "48" in answer["answer"]
    assert answer["citations"], "a grounded answer must cite its sources"
    for citation in answer["citations"]:
        assert citation["document"] and citation["page"] >= 1
    assert "SOP-06" in {c["document"] for c in answer["citations"]}

    # A question no document answers: refused with a reason and no citations.
    refusal = ask(engineer, "What is the tariff per kWh for commercial consumers?")
    assert refusal["refused"] is True
    assert refusal["reason"]
    assert refusal["citations"] == []
