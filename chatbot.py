"""
기능 B — 식품 법규 프레임워크 Q&A 챗봇
CLI 메인 진입점

사용법:
    python chatbot.py ingest     # 엑셀 → 벡터 DB 구축
    python chatbot.py chat       # 대화형 Q&A 시작
    python chatbot.py status     # 벡터 DB 상태 확인
"""

import argparse
import logging
import os
import sys

import yaml
from dotenv import load_dotenv

from src.doc_loader import DocumentLoader
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.rag_chain import RAGChain

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config() -> dict:
    """설정 파일 + 환경변수 로드."""
    load_dotenv()

    config_path = os.path.join(os.path.dirname(__file__), "config_chatbot.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # .env에서 API 키 로드
    config["openai_api_key"] = os.getenv("OPENAI_API_KEY", "")

    if not config["openai_api_key"]:
        logger.warning("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")

    return config


def cmd_ingest(config: dict):
    """
    엑셀 문서를 로드하여 벡터 DB에 저장.
    누나의 엑셀 파일을 data/framework/ 폴더에 넣고 이 명령 실행.
    """
    print("\n" + "=" * 60)
    print("  법규 프레임워크 문서 → 벡터 DB 구축")
    print("=" * 60)

    # 1. 엑셀 로드 & 텍스트 변환
    loader = DocumentLoader(config)
    chunks = loader.load_all()

    if not chunks:
        print("\n⚠️  로드된 문서가 없습니다.")
        print(f"   data/framework/ 폴더에 엑셀 파일을 넣어주세요.")
        print(f"   현재 경로: {os.path.abspath(config['documents']['framework_dir'])}")
        return

    print(f"\n✅ {len(chunks)}개 텍스트 청크 생성 완료")

    # 2. 텍스트 → 벡터 변환 (임베딩)
    print("\n임베딩 변환 중...")
    embedder = Embedder(config)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.embed_texts(texts)

    valid_count = sum(1 for e in embeddings if e)
    print(f"✅ {valid_count}/{len(texts)}개 임베딩 완료")

    # 3. 벡터 DB에 저장
    print("\n벡터 DB 저장 중...")
    store = VectorStore(config)
    store.clear()  # 기존 데이터 초기화 후 새로 저장
    metadatas = [chunk["metadata"] for chunk in chunks]
    store.add_documents(texts, embeddings, metadatas)

    print(f"\n✅ 벡터 DB 구축 완료!")
    print(f"   저장된 문서: {store.count()}개")
    print(f"   이제 'python chatbot.py chat'으로 질문할 수 있습니다.")


def cmd_chat(config: dict):
    """대화형 Q&A 챗봇 시작."""
    print("\n" + "=" * 60)
    print("  🤖 식품 법규 Q&A 챗봇")
    print("=" * 60)

    # 초기화
    embedder = Embedder(config)
    store = VectorStore(config)

    if store.count() == 0:
        print("\n⚠️  벡터 DB가 비어있습니다.")
        print("   먼저 'python chatbot.py ingest'를 실행하여 문서를 로드하세요.")
        return

    print(f"\n📚 로드된 법규 문서: {store.count()}개")
    print("   질문을 입력하세요. (종료: 'quit' 또는 'q')\n")

    rag = RAGChain(config, embedder, store)

    while True:
        try:
            question = input("👤 질문: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n챗봇을 종료합니다. 감사합니다!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "q", "exit", "종료"):
            print("\n챗봇을 종료합니다. 감사합니다!")
            break

        # RAG 기반 답변 생성
        result = rag.ask(question)

        # 답변 출력
        print(f"\n🤖 답변:\n{result['answer']}")

        # 출처 정보 출력
        if result["sources"]:
            print(f"\n📎 참고 문서 ({len(result['sources'])}건):")
            for i, src in enumerate(result["sources"], 1):
                meta = src["metadata"]
                print(
                    f"   {i}. {meta.get('source', '?')} "
                    f"| {meta.get('country', '?')} "
                    f"| 유사도: {src['similarity']}"
                )
        print()


def cmd_status(config: dict):
    """벡터 DB 상태 확인."""
    print("\n" + "=" * 60)
    print("  벡터 DB 상태")
    print("=" * 60)

    store = VectorStore(config)
    count = store.count()

    # 엑셀 파일 목록
    fw_dir = config.get("documents", {}).get("framework_dir", "data/framework")
    if os.path.exists(fw_dir):
        files = [f for f in os.listdir(fw_dir) if f.endswith((".xlsx", ".xls"))]
    else:
        files = []

    print(f"\n  엑셀 파일 폴더: {os.path.abspath(fw_dir)}")
    print(f"  엑셀 파일 수: {len(files)}개")
    for f in files:
        print(f"    - {f}")

    print(f"\n  벡터 DB 경로: {os.path.abspath(config['vector_store']['persist_dir'])}")
    print(f"  저장된 문서 (청크): {count}개")
    print(f"  임베딩 모델: {config['embedding']['model']}")
    print(f"  LLM 모델: {config['llm']['model']}")

    if count == 0:
        print("\n  ⚠️  벡터 DB가 비어있습니다.")
        print("     'python chatbot.py ingest'를 실행하여 문서를 로드하세요.")
    else:
        print(f"\n  ✅ 챗봇 사용 준비 완료!")
        print("     'python chatbot.py chat'으로 질문을 시작하세요.")


def main():
    parser = argparse.ArgumentParser(
        description="식품 법규 프레임워크 Q&A 챗봇"
    )
    parser.add_argument(
        "command",
        choices=["ingest", "chat", "status"],
        help="ingest: 엑셀→벡터DB 구축 | chat: Q&A 시작 | status: 상태 확인",
    )
    args = parser.parse_args()

    config = load_config()

    if args.command == "ingest":
        cmd_ingest(config)
    elif args.command == "chat":
        cmd_chat(config)
    elif args.command == "status":
        cmd_status(config)


if __name__ == "__main__":
    main()
