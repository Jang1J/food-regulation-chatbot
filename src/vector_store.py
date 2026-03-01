"""
벡터 저장소 모듈
- ChromaDB 기반 벡터 저장 및 유사도 검색
"""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, config: dict):
        persist_dir = config.get("vector_store", {}).get(
            "persist_dir", "data/vectordb"
        )
        collection_name = config.get("vector_store", {}).get(
            "collection_name", "food_regulations"
        )
        self.top_k = config.get("llm", {}).get("top_k_results", 5)
        self.threshold = config.get("llm", {}).get("similarity_threshold", 0.6)

        # ChromaDB 클라이언트 초기화 (로컬 파일 기반)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # 코사인 유사도 사용
        )
        logger.info(
            f"벡터 저장소 초기화: {persist_dir} "
            f"(컬렉션: {collection_name}, "
            f"기존 문서: {self.collection.count()}개)"
        )

    def add_documents(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        ids: Optional[list[str]] = None,
    ):
        """
        문서(텍스트 + 벡터 + 메타데이터)를 벡터 저장소에 추가.
        """
        if not ids:
            # 기존 문서 수 기반으로 ID 생성
            existing = self.collection.count()
            ids = [f"doc_{existing + i}" for i in range(len(texts))]

        # 빈 임베딩 필터링
        valid = [
            (t, e, m, i)
            for t, e, m, i in zip(texts, embeddings, metadatas, ids)
            if e  # 빈 벡터가 아닌 것만
        ]

        if not valid:
            logger.warning("추가할 유효한 문서가 없습니다.")
            return

        v_texts, v_embeddings, v_metadatas, v_ids = zip(*valid)

        # 배치 처리 (ChromaDB는 한 번에 5000개 이하 권장)
        batch_size = 500
        for i in range(0, len(v_texts), batch_size):
            end = min(i + batch_size, len(v_texts))
            self.collection.add(
                documents=list(v_texts[i:end]),
                embeddings=list(v_embeddings[i:end]),
                metadatas=list(v_metadatas[i:end]),
                ids=list(v_ids[i:end]),
            )

        logger.info(f"벡터 저장소에 {len(v_texts)}개 문서 추가 완료")

    def search(
        self,
        query_embedding: list[float],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        질문 벡터와 가장 유사한 문서를 검색.

        반환:
        [
            {
                "text": "문서 내용",
                "metadata": {...},
                "similarity": 0.94,
            },
            ...
        ]
        """
        if not query_embedding:
            return []

        k = top_k or self.top_k

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        # ChromaDB의 코사인 거리 → 유사도 변환 (distance = 1 - similarity)
        search_results = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                similarity = 1 - dist  # 코사인 거리를 유사도로 변환
                if similarity >= self.threshold:
                    search_results.append({
                        "text": doc,
                        "metadata": meta,
                        "similarity": round(similarity, 4),
                    })

        logger.info(
            f"검색 결과: {len(search_results)}개 "
            f"(임계값 {self.threshold} 이상)"
        )
        return search_results

    def clear(self):
        """벡터 저장소 초기화 (모든 문서 삭제)."""
        collection_name = self.collection.name
        self.client.delete_collection(collection_name)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("벡터 저장소 초기화 완료")

    def count(self) -> int:
        """저장된 문서 수 반환."""
        return self.collection.count()
