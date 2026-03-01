# Food Regulation Chatbot

RAG(Retrieval-Augmented Generation) 기반 식품 법규 프레임워크 Q&A 챗봇

엑셀 형태의 법규 문서를 벡터 DB에 저장하고, 유사도 검색 + GPT 답변 생성으로 법규 관련 질문에 답변합니다.

## 파이프라인

```
엑셀 문서 → 텍스트 청킹 → 임베딩(OpenAI) → ChromaDB 저장 → 질문 시 유사도 검색 → GPT 답변 생성
```

## 프로젝트 구조

```
├── chatbot.py               # CLI 진입점
├── chatbot_web.py            # Streamlit 웹 챗봇 UI
├── config_chatbot.yaml       # 임베딩, LLM, 벡터 DB 설정
├── .env.example              # 환경변수 템플릿
├── requirements.txt
├── data/
│   └── framework/            # 법규 엑셀 파일 위치
└── src/
    ├── doc_loader.py          # 엑셀 로드 및 텍스트 청킹
    ├── embedder.py            # OpenAI Embedding API
    ├── vector_store.py        # ChromaDB 벡터 저장/검색
    └── rag_chain.py           # RAG 체인 (검색 → 답변 생성)
```

## 설치 및 실행

```bash
pip install -r requirements.txt

cp .env.example .env
# .env 파일에 OPENAI_API_KEY 입력
```

```bash
# 1. 엑셀 문서를 data/framework/ 폴더에 배치

# 2. 벡터 DB 구축
python chatbot.py ingest

# 3-a. CLI 챗봇
python chatbot.py chat

# 3-b. 웹 챗봇
streamlit run chatbot_web.py

# 상태 확인
python chatbot.py status
```

## 환경변수

| 변수 | 설명 |
|------|------|
| `OPENAI_API_KEY` | OpenAI API 키 (임베딩 + 답변 생성) |

## 기술 스택

- Python 3.10+
- OpenAI GPT-4o-mini (답변 생성)
- OpenAI text-embedding-3-small (벡터 임베딩)
- ChromaDB (벡터 DB)
- Streamlit (웹 UI)
