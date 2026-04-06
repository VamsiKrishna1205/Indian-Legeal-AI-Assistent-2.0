import streamlit as st
import requests

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="⚖️ Legal AI Assistant", layout="wide")

st.title("⚖️ AI Legal Assistant (Indian Laws)")
st.markdown("Ask any legal question...")

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
query = st.chat_input("Ask your legal question...")

if query:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Call FastAPI
    with st.chat_message("assistant"):
        with st.spinner("Thinking... ⚖️"):
            try:
                response = requests.post(API_URL, json={"query": query})

                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "No answer found")

                    st.markdown(answer)

                    # Save response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                else:
                    st.error("API Error")

            except Exception as e:
                st.error(f"Error: {str(e)}")