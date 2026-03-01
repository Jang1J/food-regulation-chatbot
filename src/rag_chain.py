"""
RAG 체인 모듈
- 벡터 검색 + GPT 답변 생성을 통합
- 질문 → 관련 법규 검색 → GPT 답변 → 출처 포함 응답
"""

import logging

from openai import OpenAI

from src.embedder import Embedder
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGChain:
    def __init__(self, config: dict, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store
        self.config = config

        # LLM 설정
        self.model = config.get("llm", {}).get("model", "gpt-4o-mini")
        self.temperature = config.get("llm", {}).get("temperature", 0.2)
        self.max_tokens = config.get("llm", {}).get("max_tokens", 800)
        self.system_prompt = config.get("system_prompt", "")
        self.client = OpenAI(api_key=config.get("openai_api_key", ""))

    def ask(self, question: str) -> dict:
        """
        사용자 질문에 대해 RAG 기반 답변을 생성.

        반환:
        {
            "answer": "GPT가 생성한 답변",
            "sources": [
                {"text": "참고 문서 내용", "metadata": {...}, "similarity": 0.94},
                ...
            ],
            "has_relevant_docs": True/False,
        }
        """
        logger.info(f"질문: {question}")

        # 1단계: 질문을 벡터로 변환
        query_embedding = self.embedder.embed_query(question)
        if not query_embedding:
            return {
                "answer": "질문 처리 중 오류가 발생했습니다. 다시 시도해주세요.",
                "sources": [],
                "has_relevant_docs": False,
            }

        # 2단계: 벡터 DB에서 관련 문서 검색
        search_results = self.vector_store.search(query_embedding)

        # 3단계: 관련 문서가 없는 경우
        if not search_results:
            logger.info("관련 문서를 찾지 못했습니다.")
            return {
                "answer": (
                    "현재 법규 프레임워크에서 해당 질문과 관련된 정보를 "
                    "찾지 못했습니다.\n\n"
                    "다음을 확인해주세요:\n"
                    "- 질문을 더 구체적으로 해보세요 (국가명, 품목, 규정 유형 등)\n"
                    "- 현재 프레임워크에 포함된 국가인지 확인해주세요"
                ),
                "sources": [],
                "has_relevant_docs": False,
            }

        # 4단계: 검색된 문서를 컨텍스트로 구성
        context = self._build_context(search_results)

        # 5단계: GPT에게 질문 + 컨텍스트 전달하여 답변 생성
        answer = self._generate_answer(question, context)

        return {
            "answer": answer,
            "sources": search_results,
            "has_relevant_docs": True,
        }

    def _build_context(self, search_results: list[dict]) -> str:
        """검색 결과를 GPT에게 전달할 컨텍스트 문자열로 구성."""
        context_parts = []
        for i, result in enumerate(search_results, 1):
            meta = result["metadata"]
            source_info = f"[출처: {meta.get('source', '알 수 없음')}"
            if meta.get("country"):
                source_info += f" | 국가: {meta['country']}"
            if meta.get("sheet"):
                source_info += f" | 시트: {meta['sheet']}"
            source_info += f" | 유사도: {result['similarity']}]"

            context_parts.append(
                f"--- 참고문서 {i} {source_info} ---\n{result['text']}"
            )

        return "\n\n".join(context_parts)

    def _generate_answer(self, question: str, context: str) -> str:
        """GPT를 호출하여 답변 생성."""
        user_message = (
            f"[참고 문서]\n{context}\n\n"
            f"[질문]\n{question}\n\n"
            f"위 참고 문서만을 근거로 질문에 답변해주세요. "
            f"반드시 출처를 명시해주세요."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer = response.choices[0].message.content.strip()
            logger.info(f"답변 생성 완료 ({len(answer)}자)")
            return answer

        except Exception as e:
            logger.error(f"GPT 답변 생성 실패: {e}")
            return (
                "답변 생성 중 오류가 발생했습니다. "
                "API 키와 크레딧을 확인해주세요."
            )
