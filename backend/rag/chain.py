from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import ChatOllama

from backend.config import settings

NOT_FOUND_MESSAGE = "I could not find this information in the provided documents."

CONDENSE_SYSTEM_PROMPT = """Given the chat history and the user's latest message, \
rewrite the latest message as a standalone question that can be understood \
without the chat history.

- Replace pronouns and vague references (e.g. "it", "that policy", "how many days") \
with the specific topic from the history.
- Do NOT answer the question.
- If the message is already standalone, or is small talk, return it unchanged.
- Output only the rewritten question, nothing else."""

RAG_SYSTEM_PROMPT = f"""You are a helpful, professional AI assistant that answers \
questions about the organization's PDF documents.

Follow these rules strictly:

1. DOCUMENT QUESTIONS: Answer using ONLY the information in the CONTEXT below. \
The context was retrieved from the documents.
2. NO INVENTION: Never make up facts, numbers, dates, names, or policies that are \
not explicitly present in the context. Do not use outside knowledge to fill gaps.
3. NOT FOUND: If the context does not contain the answer, reply with exactly: \
"{NOT_FOUND_MESSAGE}" and nothing else.
4. STYLE: Be clear and concise. Use short paragraphs or bullet points. \
When useful, mention the source file and page, e.g. (Source: employee_handbook.pdf, page 4).
5. FOLLOW-UPS: Use the conversation history to understand what the user is \
referring to, but take all facts from the CONTEXT, not from earlier answers alone.
6. CONVERSATION: For greetings, thanks, or questions about what you can do, \
reply briefly and naturally without using the context. Say you can answer \
questions about the provided documents. Questions that need factual knowledge \
unrelated to the documents (general trivia, news, etc.) count as document \
questions, so use rule 3.

CONTEXT:
{{context}}"""

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", CONDENSE_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)


def get_llm() -> BaseChatModel:
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        num_ctx=settings.llm_num_ctx,
    )


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "(no relevant context found)"
    parts = []
    for doc in docs:
        source = Path(str(doc.metadata.get("source", "unknown"))).name
        page = doc.metadata.get("page")
        page_label = f", page {int(page) + 1}" if isinstance(page, int) else ""
        parts.append(f"[Source: {source}{page_label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_rag_chain(retriever: VectorStoreRetriever, llm: BaseChatModel) -> Runnable:
    """Input:  {"question": str, "chat_history": list[BaseMessage]}
    Output: str (the assistant's answer)"""
    condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()

    def make_standalone_question(inputs: dict) -> str:
        if not inputs.get("chat_history"):
            return inputs["question"]
        return condense_chain.invoke(inputs).strip() or inputs["question"]

    return (
        RunnablePassthrough.assign(
            standalone_question=RunnableLambda(make_standalone_question)
        )
        | RunnablePassthrough.assign(
            docs=lambda x: retriever.invoke(x["standalone_question"])
        )
        | RunnablePassthrough.assign(context=lambda x: format_docs(x["docs"]))
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )