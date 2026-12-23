import pytest

from rag import load_data, make_chunks
from live_rag import get_answer_live


@pytest.fixture
def chunks():
    articles, questions, guards = load_data()
    return make_chunks(articles, "article")


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "When does an upgrade to a bigger plan start working?",
            "upgrade takes effect immediately",
        ),
        (
            "Will my unused postpaid data carry over?",
            "roll over up to 50 GB",
        ),
        (
            "How much does international roaming cost for 10 days?",
            "INR 649",
        ),
        (
            "How quickly is my replacement SIM activated?",
            "within 4 hours",
        ),
        (
            "I was charged twice for my bill. When will I get my refund?",
            "7 working days",
        ),
        (
            "How long does a refund of a double charge take?",
            "7 working days",
        ),
        (
            "My router stopped working. Can I replace it?",
            "free of charge within 30 days",
        ),
        (
            "I lost my SIM. How much is a replacement?",
            "INR 100",
        ),
        (
            "My fibre internet was down for two days. Will I receive compensation?",
            "INR 40 per day",
        ),
    ],
)
def test_customer_questions(chunks, question, expected):
    answer = get_answer_live(chunks, question)

    assert expected.lower() in answer.lower()


def test_off_topic_question_returns_fallback(chunks):
    answer = get_answer_live(chunks, "What is the capital of France?")

    assert answer == "I don't have the information. Please contact support."