"""
기능 B — 식품 법규 Q&A 웹 챗봇 (Streamlit)

실행:
    streamlit run chatbot_web.py
"""

import os
import logging

import yaml
import streamlit as st
from dotenv import load_dotenv

from src.embedder import Embedder
from src.vector_store import VectorStore
from src.rag_chain import RAGChain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_resource
def init_rag():
    """RAG 시스템 초기화 (캐싱하여 매번 재초기화 방지)."""
    load_dotenv()

    config_path = os.path.join(os.path.dirname(__file__), "config_chatbot.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["openai_api_key"] = os.getenv("OPENAI_API_KEY", "")

    embedder = Embedder(config)
    store = VectorStore(config)
    rag = RAGChain(config, embedder, store)

    return rag, store


def main():
    # ── 페이지 설정 ──
    st.set_page_config(
        page_title="식품 법규 Q&A 챗봇",
        page_icon="📋",
        layout="centered",
    )

    # ── 헤더 ──
    st.title("📋 식품 법규 프레임워크 Q&A")
    st.caption(
        "글로벌 시장 확대를 위한 Next 국가 식품 법규 프레임워크 구축 | "
        "AI 활용 방안 2"
    )

    # ── RAG 시스템 초기화 ──
    try:
        rag, store = init_rag()
        doc_count = store.count()
    except Exception as e:
        st.error(f"시스템 초기화 오류: {e}")
        st.stop()

    # ── 사이드바 ──
    with st.sidebar:
        st.header("시스템 정보")
        st.metric("로드된 법규 문서", f"{doc_count}개")

        st.divider()
        st.subheader("사용 방법")
        st.markdown(
            """
            1. 법규 관련 질문을 입력하세요
            2. AI가 프레임워크 문서에서 관련 내용을 검색합니다
            3. 검색된 법규를 근거로 답변을 생성합니다

            **질문 예시:**
            - 미국에 라면 수출 시 나트륨 표시 기준은?
            - EU 식품첨가물 규정은 어떻게 되나요?
            - 일본의 잔류농약 기준치는?
            """
        )

        st.divider()
        st.caption("⚠️ AI 답변은 참고용이며, 정확한 내용은 원문을 확인하세요.")

        if st.button("대화 기록 초기화"):
            st.session_state.messages = []
            st.rerun()

    # ── 벡터 DB 비어있을 때 경고 ──
    if doc_count == 0:
        st.warning(
            "⚠️ 벡터 DB가 비어있습니다. "
            "먼저 `python chatbot.py ingest`를 실행하여 "
            "법규 문서를 로드하세요."
        )
        st.stop()

    # ── 대화 기록 초기화 ──
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ── 이전 대화 표시 ──
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            # 출처 정보가 있으면 표시
            if message.get("sources"):
                with st.expander(f"📎 참고 문서 ({len(message['sources'])}건)"):
                    for i, src in enumerate(message["sources"], 1):
                        meta = src["metadata"]
                        st.markdown(
                            f"**{i}.** {meta.get('source', '?')} | "
                            f"국가: {meta.get('country', '?')} | "
                            f"유사도: {src['similarity']}"
                        )
                        st.code(src["text"][:200] + "...", language=None)

    # ── 사용자 입력 ──
    if question := st.chat_input("법규에 대해 질문하세요..."):
        # 사용자 메시지 표시
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })
        with st.chat_message("user"):
            st.markdown(question)

        # AI 답변 생성
        with st.chat_message("assistant"):
            with st.spinner("법규 문서를 검색하고 답변을 생성하는 중..."):
                result = rag.ask(question)

            st.markdown(result["answer"])

            # 출처 표시
            if result["sources"]:
                with st.expander(
                    f"📎 참고 문서 ({len(result['sources'])}건)"
                ):
                    for i, src in enumerate(result["sources"], 1):
                        meta = src["metadata"]
                        st.markdown(
                            f"**{i}.** {meta.get('source', '?')} | "
                            f"국가: {meta.get('country', '?')} | "
                            f"유사도: {src['similarity']}"
                        )
                        st.code(src["text"][:200] + "...", language=None)

        # 대화 기록에 저장
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
        })


if __name__ == "__main__":
    main()
