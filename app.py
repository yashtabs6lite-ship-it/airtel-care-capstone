import json
import streamlit as st

from rag import load_data, make_chunks, get_answer
from guards import guard
from mock_llm import FALLBACK, REFUSAL


st.set_page_config(
    page_title="Airtel Care Desk",
    page_icon="📞",
    layout="centered"
)


@st.cache_resource
def load_chunk_store():
    articles, questions, guards = load_data()

    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)

    chunks = make_chunks(articles, choice["strategy"])

    return chunks, choice


chunks, choice = load_chunk_store()


st.title("Airtel Customer Care Desk")

if "history" not in st.session_state:
    st.session_state.history = []


question = st.text_input(
    "Ask the care desk",
    key="question"
)

if st.button("Ask", key="ask"):

    decision = guard(question)

    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)

    else:
        answer = get_answer(
            chunks,
            question,
            choice["k"],
            choice["threshold"]
        )

        if answer in (FALLBACK, REFUSAL):
            outcome = answer
            st.error(answer)

        else:
            outcome = answer
            st.success(answer)

    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })


st.sidebar.title("Question History")

for item in st.session_state.history:
    st.sidebar.markdown(f"**Question:** {item['question']}")
    st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
    st.sidebar.divider()