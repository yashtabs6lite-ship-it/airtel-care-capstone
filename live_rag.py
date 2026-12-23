import re

from rag import SYSTEM_PROMPT
from mock_llm import FALLBACK


SYNONYMS = {
    "charged": "charge",
    "charges": "charge",
    "charging": "charge",
    "twice": "duplicate",
    "double": "duplicate",
    "refunded": "refund",
    "refunding": "refund",
    "replacement": "replace",
    "replaced": "replace",
    "broken": "faulty",
    "stopped": "faulty",
    "bigger": "upgrade",
    "larger": "upgrade",
    "carry": "rollover",
    "over": "rollover",
    "cost": "price",
    "costs": "price",
    "expensive": "price",
    "activate": "activation",
    "activated": "activation",
    "working": "activation",
    "quickly": "time",
    "fast": "time",
    "compensation": "credit",
    "money": "refund",
    "back": "refund",
}

STOPWORDS = {
    "i", "my", "me", "is", "are", "was", "were",
    "the", "a", "an", "and", "or", "but", "to",
    "for", "of", "in", "on", "at", "by", "can",
    "will", "would", "could", "should", "do",
    "does", "did", "how", "what", "when", "where",
    "who", "why", "much", "many", "it", "this",
    "that", "get", "your", "you", "we", "they",
    "their", "be", "been", "being", "have", "has",
    "had", "with", "after", "before", "from",
    "someone", "come", "check", "take", "long",
}


def normalize(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())

    result = []

    for token in tokens:
        if token in STOPWORDS:
            continue

        token = SYNONYMS.get(token, token)

        if token not in result:
            result.append(token)

    return result

def get_intent(question):
    q = question.lower()

    if any(x in q for x in ["how much", "price", "cost", "fee"]):
        return "price"

    if any(x in q for x in ["how long", "how quickly", "when", "start working", "activated"]):
        return "time"

    if any(x in q for x in ["carry over", "roll over", "unused data"]):
        return "rollover"

    if any(x in q for x in ["upgrade", "bigger plan", "larger plan"]):
        return "upgrade"

    if any(x in q for x in ["refund", "money back", "charged twice", "double charge"]):
        return "refund"

    if any(x in q for x in [
        "credit",
        "compensation",
        "internet down",
        "outage",
        "connection down",
        "service down",
        "internet was down",
        "fibre was down"
    ]):
        return "credit"

    return None



def get_answer_live(chunks, question):
    query_terms = set(normalize(question))

    if len(query_terms) < 2:
        return FALLBACK

    intent = get_intent(question)

    best_chunk = None
    best_score = 0
    best_overlap = 0

    for chunk in chunks:
        article_terms = set(normalize(chunk["text"]))

        overlap = len(query_terms & article_terms)
        score = overlap / max(len(query_terms), 1)

        if score > best_score:
            best_score = score
            best_overlap = overlap
            best_chunk = chunk
    if intent == "credit":
        best_chunk = next(
            (chunk for chunk in chunks if chunk["article_id"] == "K11"),
            best_chunk
        )
    if best_chunk is None or best_score < 0.25 or best_overlap < 2:
        return FALLBACK

    sentences = re.split(r"(?<=[.!?])\s+", best_chunk["text"])

    best_sentence = None
    sentence_score = 0

    for sentence in sentences:
        terms = set(normalize(sentence))
        overlap = len(query_terms & terms)
        score = overlap / max(len(query_terms), 1)

        if intent == "price" and any(
            word in terms for word in ["price", "inr", "fee"]
        ):
            score += 0.5

        if intent == "time" and any(
            word in terms for word in ["within", "immediately", "days", "hours"]
        ):
            score += 0.5

        if intent == "rollover" and "rollover" in terms:
            score += 0.5

        if intent == "upgrade" and "upgrade" in terms:
            score += 0.5

        if intent == "refund" and "refund" in terms:
            score += 0.5

        if intent == "credit" and "credit" in terms:
            score += 0.5

        if score > sentence_score:
            sentence_score = score
            best_sentence = sentence

    if best_sentence is None or sentence_score < 0.25:
        return FALLBACK

    return best_sentence