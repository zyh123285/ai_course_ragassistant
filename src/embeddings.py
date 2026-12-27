"""可扩展的向量化后端：默认 TF-IDF（字符 + 词 n-gram），可选 BGE。"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .config import bge_device, bge_enabled, bge_model_name
from .text_utils import tokenize


class EmbeddingBackend(ABC):
    """
    向量化后端统一接口。

    新增后端（如 E5、BGE-M3、OpenAI Embeddings）只需实现本接口，并在
    index.py 的 load_embedding_backend 中注册名称即可参与向量召回。
    embed_query 必须返回 L2 归一化后的查询向量；检索器使用余弦相似度。
    """

    name: str = "base"

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> "EmbeddingBackend":
        """在知识库切块上拟合/加载后端。"""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> Any:
        """返回文档矩阵（scipy 稀疏矩阵或二维 numpy 数组，行已归一化）。"""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """返回一维、L2 归一化的查询向量。"""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """保存后端自身参数；文档向量矩阵由 KnowledgeIndex 单独保存。"""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> "EmbeddingBackend":
        """从索引目录恢复用于查询编码的后端。"""

    def config(self) -> dict[str, Any]:
        """写入索引元数据的可序列化配置。"""

        return {}


class TfidfEmbeddingBackend(EmbeddingBackend):
    """默认向量后端：字符 n-gram 与 jieba 词 n-gram 的 TF-IDF 拼接。"""

    name = "tfidf"
    FILENAME = "tfidf.joblib"

    def __init__(
        self,
        char_ngram_range: tuple[int, int] = (2, 5),
        word_ngram_range: tuple[int, int] = (1, 2),
        char_max_features: int = 120_000,
        word_max_features: int = 80_000,
    ) -> None:
        self.char_ngram_range = tuple(char_ngram_range)
        self.word_ngram_range = tuple(word_ngram_range)
        self.char_max_features = int(char_max_features)
        self.word_max_features = int(word_max_features)
        self.vectorizer: FeatureUnion | None = None

    def _build_vectorizer(self) -> FeatureUnion:
        """构造字符块 + 词块两路 TF-IDF；词块使用项目统一的中文分词器。"""

        return FeatureUnion(
            [
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=self.char_ngram_range,
                        lowercase=True,
                        sublinear_tf=True,
                        norm="l2",
                        max_features=self.char_max_features,
                        dtype=np.float32,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        tokenizer=tokenize,
                        preprocessor=None,
                        token_pattern=None,
                        lowercase=False,
                        ngram_range=self.word_ngram_range,
                        sublinear_tf=True,
                        norm="l2",
                        max_features=self.word_max_features,
                        dtype=np.float32,
                    ),
                ),
            ]
        )

    def fit(self, texts: Sequence[str]) -> "TfidfEmbeddingBackend":
        values = [str(text) for text in texts]
        if not values:
            raise ValueError("TF-IDF 后端无法在空的切块集合上拟合")
        self.vectorizer = self._build_vectorizer()
        self.vectorizer.fit(values)
        return self

    def embed_documents(self, texts: Sequence[str]):
        if self.vectorizer is None:
            raise RuntimeError("TF-IDF 后端尚未 fit，请先构建或加载索引")
        matrix = self.vectorizer.transform([str(text) for text in texts])
        # FeatureUnion 拼接后整体范数为 sqrt(2)，再归一化一次才是标准余弦向量。
        return normalize(matrix, norm="l2", copy=False)

    def embed_query(self, query: str) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("TF-IDF 后端尚未 fit，请先构建或加载索引")
        row = normalize(self.vectorizer.transform([str(query)]), norm="l2", copy=False)
        vector = np.asarray(row.toarray()[0], dtype=np.float32)
        return vector

    def save(self, directory: Path) -> None:
        if self.vectorizer is None:
            raise RuntimeError("无法保存未拟合的 TF-IDF 后端")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / self.FILENAME)

    @classmethod
    def load(cls, directory: Path) -> "TfidfEmbeddingBackend":
        path = directory / cls.FILENAME
        if not path.exists():
            raise FileNotFoundError(f"缺少 TF-IDF 向量器文件：{path}")
        backend = joblib.load(path)
        if not isinstance(backend, cls):
            raise ValueError("TF-IDF 向量器文件内容与后端类型不匹配")
        return backend

    def config(self) -> dict[str, Any]:
        return {
            "char_ngram_range": list(self.char_ngram_range),
            "word_ngram_range": list(self.word_ngram_range),
            "char_max_features": self.char_max_features,
            "word_max_features": self.word_max_features,
        }


class BGEEmbeddingBackend(EmbeddingBackend):
    """
    可选 BGE 后端（默认不启用）。

    通过 sentence-transformers 加载 BAAI/bge-small-zh-v1.5 等模型；该可选包会引入
    PyTorch。只有显式安装可选包并在 .env 设置 ENABLE_BGE=true 后才会被导入。
    """

    name = "bge"
    FILENAME = "bge_config.json"
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any | None = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "已启用 BGE，但未安装可选依赖 sentence-transformers。"
                "请执行 pip install sentence-transformers（会引入 CPU 版/合适的 PyTorch），"
                "或把 .env 中的 ENABLE_BGE 改回 false 后重建索引。"
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def fit(self, texts: Sequence[str]) -> "BGEEmbeddingBackend":
        self._ensure_model()
        return self

    def embed_documents(self, texts: Sequence[str]):
        model = self._ensure_model()
        matrix = model.encode(
            [str(text) for text in texts],
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        matrix = np.asarray(matrix, dtype=np.float32)
        return normalize(matrix, norm="l2", copy=False)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._ensure_model()
        vector = model.encode(
            [self.QUERY_INSTRUCTION + str(query)],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vector, dtype=np.float32)[0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        config = {"model_name": self.model_name, "device": self.device}
        (directory / self.FILENAME).write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "BGEEmbeddingBackend":
        path = directory / cls.FILENAME
        if not path.exists():
            raise FileNotFoundError(f"缺少 BGE 配置文件：{path}")
        config = json.loads(path.read_text(encoding="utf-8"))
        backend = cls(model_name=str(config["model_name"]), device=str(config.get("device", "cpu")))
        # 尽早检查可选依赖和模型能否加载，避免用户提问时才看到缺失依赖错误。
        backend._ensure_model()
        return backend

    def config(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "device": self.device}


def create_embedding_backend(use_bge: bool | None = None) -> EmbeddingBackend:
    """按 .env 的 ENABLE_BGE 创建后端；默认返回轻量 TF-IDF。"""

    enable = bge_enabled() if use_bge is None else bool(use_bge)
    if enable:
        return BGEEmbeddingBackend(model_name=bge_model_name(), device=bge_device())
    return TfidfEmbeddingBackend()
