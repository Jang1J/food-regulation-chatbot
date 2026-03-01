"""
엑셀 법규 문서 로더 모듈
- 엑셀 파일을 읽어 텍스트 청크로 변환
- 누나의 엑셀 구조에 맞게 변환 로직 조정 가능
"""

import os
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DocumentLoader:
    def __init__(self, config: dict):
        self.framework_dir = config.get("documents", {}).get(
            "framework_dir", "data/framework"
        )
        self.supported_ext = config.get("documents", {}).get(
            "supported_extensions", [".xlsx", ".xls"]
        )
        self.chunk_size = config.get("embedding", {}).get("chunk_size", 800)
        self.chunk_overlap = config.get("embedding", {}).get("chunk_overlap", 100)

    def load_all(self) -> list[dict]:
        """
        framework_dir 내 모든 엑셀 파일을 로드하여 청크 리스트로 반환.

        반환 형식:
        [
            {
                "text": "변환된 텍스트 내용",
                "metadata": {
                    "source": "파일명",
                    "sheet": "시트명",
                    "country": "국가명",
                    "row_index": 0,
                }
            },
            ...
        ]
        """
        all_chunks = []

        if not os.path.exists(self.framework_dir):
            logger.warning(f"문서 폴더가 없습니다: {self.framework_dir}")
            return all_chunks

        files = [
            f
            for f in os.listdir(self.framework_dir)
            if os.path.splitext(f)[1].lower() in self.supported_ext
        ]

        if not files:
            logger.warning(f"엑셀 파일이 없습니다: {self.framework_dir}")
            return all_chunks

        for filename in files:
            filepath = os.path.join(self.framework_dir, filename)
            logger.info(f"엑셀 로딩: {filename}")
            try:
                chunks = self._load_excel(filepath, filename)
                all_chunks.extend(chunks)
                logger.info(f"  → {len(chunks)}개 청크 생성")
            except Exception as e:
                logger.error(f"  → 로딩 실패: {e}")

        logger.info(f"전체 {len(all_chunks)}개 청크 생성 완료")
        return all_chunks

    def _load_excel(self, filepath: str, filename: str) -> list[dict]:
        """
        엑셀 파일 1개를 로드하여 청크 리스트로 변환.

        ★ 이 함수를 누나의 실제 엑셀 구조에 맞게 수정하면 됩니다 ★

        현재 가정하는 엑셀 구조:
        - 시트명 = 국가명 (예: "미국", "EU", "중국")
        - 각 시트의 컬럼: 분류 | 법규명 | 조항 | 내용 | (기타 컬럼들...)
        """
        chunks = []
        xls = pd.ExcelFile(filepath)

        for sheet_name in xls.sheet_names:
            df = pd.read_excel(filepath, sheet_name=sheet_name)

            if df.empty:
                continue

            # 방법 1: 행 단위 변환 (컬럼이 있는 구조화된 엑셀)
            if self._is_structured(df):
                row_chunks = self._convert_structured(df, filename, sheet_name)
                chunks.extend(row_chunks)
            else:
                # 방법 2: 셀 텍스트 합쳐서 청킹 (비구조화 엑셀)
                text_chunks = self._convert_unstructured(df, filename, sheet_name)
                chunks.extend(text_chunks)

        return chunks

    def _is_structured(self, df: pd.DataFrame) -> bool:
        """
        구조화된 엑셀인지 판별.
        컬럼명에 법규 관련 키워드가 있으면 구조화로 판단.
        """
        keywords = ["법규", "조항", "내용", "분류", "규정", "기준", "법령",
                     "regulation", "article", "content", "category"]
        col_names = " ".join(str(c).lower() for c in df.columns)
        return any(kw in col_names for kw in keywords)

    def _convert_structured(
        self, df: pd.DataFrame, filename: str, sheet_name: str
    ) -> list[dict]:
        """
        구조화된 엑셀: 각 행을 자연어 텍스트로 변환.

        예) 국가=미국, 분류=표시, 법규명=21 CFR 101, 내용=나트륨 기준...
        → "[미국] [표시] 법규: 21 CFR 101. 내용: 나트륨 기준..."
        """
        chunks = []

        for idx, row in df.iterrows():
            # 모든 컬럼의 값을 텍스트로 조합
            parts = []
            country = sheet_name  # 시트명을 국가명으로 사용

            for col in df.columns:
                val = row[col]
                if pd.isna(val) or str(val).strip() == "":
                    continue
                parts.append(f"{col}: {str(val).strip()}")

            if not parts:
                continue

            text = f"[{country}] " + " | ".join(parts)

            # 텍스트가 너무 길면 분할
            if len(text) > self.chunk_size:
                sub_chunks = self._split_text(text)
                for i, sub in enumerate(sub_chunks):
                    chunks.append({
                        "text": sub,
                        "metadata": {
                            "source": filename,
                            "sheet": sheet_name,
                            "country": country,
                            "row_index": int(idx),
                            "chunk_part": i,
                        },
                    })
            else:
                chunks.append({
                    "text": text,
                    "metadata": {
                        "source": filename,
                        "sheet": sheet_name,
                        "country": country,
                        "row_index": int(idx),
                    },
                })

        return chunks

    def _convert_unstructured(
        self, df: pd.DataFrame, filename: str, sheet_name: str
    ) -> list[dict]:
        """
        비구조화 엑셀: 모든 셀의 텍스트를 합쳐서 청킹.
        """
        # 모든 셀의 텍스트를 하나로 합침
        all_text = []
        for _, row in df.iterrows():
            row_text = " ".join(
                str(val).strip()
                for val in row
                if pd.notna(val) and str(val).strip()
            )
            if row_text:
                all_text.append(row_text)

        combined = "\n".join(all_text)

        # 청크로 분할
        sub_chunks = self._split_text(combined)
        chunks = []
        for i, sub in enumerate(sub_chunks):
            chunks.append({
                "text": f"[{sheet_name}] {sub}",
                "metadata": {
                    "source": filename,
                    "sheet": sheet_name,
                    "country": sheet_name,
                    "chunk_part": i,
                },
            })

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """
        긴 텍스트를 chunk_size 단위로 분할.
        chunk_overlap 만큼 겹치게 하여 문맥 유지.
        """
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += self.chunk_size - self.chunk_overlap
        return chunks
