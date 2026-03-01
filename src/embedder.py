"""
텍스트 임베딩 모듈
- OpenAI Embedding API를 사용하여 텍스트를 벡터로 변환
"""

import logging
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, config: dict):
        self.api_key = config.get("openai_api_key", "")
        self.model = config.get("embedding", {}).get(
            "model", "text-embedding-3-small"
        )
        self.client = OpenAI(api_key=self.api_key)

    def embed_text(self, text: str) -> list[float]:
        """단일 텍스트를 벡터로 변환."""
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"임베딩 실패: {e}")
            return []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        여러 텍스트를 배치로 벡터 변환.
        OpenAI API는 한 번에 여러 텍스트를 임베딩할 수 있음.
        최대 2048개씩 배치 처리.
        """
        all_embeddings = []
        batch_size = 100  # 한 번에 100개씩 처리

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                logger.info(
                    f"임베딩 진행: {min(i + batch_size, len(texts))}/{len(texts)}"
                )
            except Exception as e:
                logger.error(f"배치 임베딩 실패 ({i}~{i+batch_size}): {e}")
                # 실패한 배치는 빈 벡터로 채움
                all_embeddings.extend([[] for _ in batch])

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """
        사용자 질문을 벡터로 변환.
        (embed_text와 동일하지만, 의미적으로 구분하기 위해 별도 메서드)
        """
        return self.embed_text(query)
