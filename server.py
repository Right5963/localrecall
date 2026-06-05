#!/usr/bin/env python3
"""
embedding-search-server.py — GPU Embedding Search Server v3.0.0
完全ローカルGPU駆動の記憶検索エンジン

ポート: 18794
モデル: BAAI/bge-m3 (embedding, GPU FP16) + BAAI/bge-reranker-v2-m3 (reranker, lazy load)
検索パイプライン:
  1. FAISS (ベクトル) + BM25 (テキスト) → RRF融合
  2. Weibull減衰 + 3層昇格（Peripheral/Working/Core）
  3. クロスエンコーダリランキング（ローカルGPU、API不要）
  4. MMR多様性フィルタ（類似結果重複排除）
  5. スコープフィルタリング（パスベース自動分類）

エンドポイント:
  POST /v1/embeddings  - OpenAI互換ベクトル生成
  POST /v1/search      - ハイブリッド検索（scope, top_k, min_score対応）
  POST /v1/graph/expand - Obsidian wikilinkグラフ展開
  POST /v1/record      - importance記録
  POST /v1/reflection/check - reflection自動トリガー判定
  GET  /v1/index/status - インデックス状態
  POST /v1/index/rebuild - インデックス再構築
  GET  /health          - ヘルスチェック（tier統計、reranker状態含む）

v3.0.0 改善 (2026-03-13):
  - RRF（Reciprocal Rank Fusion）スコア融合
  - Weibull減衰モデル（k=0.8, λ=14日）
  - 3層昇格システム（Peripheral→Working→Core、Core減衰70%抑制）
  - bge-reranker-v2-m3 ローカルクロスエンコーダ（遅延ロード、GPU OOMセーフ）
  - MMR多様性フィルタ（λ=0.7）
  - スコープベースフィルタリング（9カテゴリ自動分類）
  - FAISS類似度による重複排除（O(1)、閾値0.85）
  - パターンベースカテゴリ自動分類（6カテゴリ、LLM不要）

v2 改善 (2026-02-21):
  - GPU VRAM 30%制限（フリーズ防止）
  - スロットルドインデックス構築（小バッチ + sleep）
  - 差分インデックス更新（変更ファイルのみ再エンコード）
  - encode時のGPUメモリ解放
"""

import os
import re
import sys
import time
import json
import math
import hashlib
import logging
import pickle
import sqlite3
import threading
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

# Use a local HuggingFace cache. Override with HF_HOME if you keep models elsewhere.
LOCAL_HF_CACHE = os.environ.get("HF_HOME") or os.path.join(
    os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache"), "huggingface"
)
os.environ["HF_HOME"] = LOCAL_HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = os.path.join(LOCAL_HF_CACHE, "transformers")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # pin to GPU 0 unless overridden

import asyncio
import numpy as np
import torch
import faiss
import uvicorn
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from graph_builder import ObsidianGraph

# --- Configuration (override via environment variables) ---
PORT = int(os.environ.get("EMBEDDING_PORT", "18796"))
AUTH_TOKEN = os.environ.get("EMBEDDING_AUTH_TOKEN", "local-embedding-token")
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"  # ローカルクロスエンコーダ（~560MB）
MAX_CHUNK_CHARS = 1500  # チャンクあたり最大文字数
MIN_CHUNK_CHARS = 50    # これ未満はスキップ
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.3
DEFAULT_HYBRID_ALPHA = 0.4  # 0=BM25のみ, 1=vectorのみ
DEBOUNCE_SECONDS = 60   # 60秒デバウンス（30→60、頻繁なリビルド防止）

# クロスエンコーダ設定
RERANKER_TOP_N = 20        # リランキング対象候補数
RERANKER_WEIGHT = 0.6      # リランカースコア重み（0.6リランカー + 0.4元スコア）
RERANKER_ENABLED = True    # リランカー有効/無効

# MMR（Maximal Marginal Relevance）設定
MMR_LAMBDA = 0.7           # 関連性と多様性のバランス（1=関連性のみ, 0=多様性のみ）
MMR_ENABLED = True         # MMR有効/無効

# Scope rules: map a path substring to a scope label used for filtering.
# Customize these to match your own folder layout.
SCOPE_PATH_RULES = [
    (r"errors[/\\]", "errors"),
    (r"lessons", "lessons"),
    (r"resources", "resources"),
    (r"projects", "projects"),
    (r"memory[/\\]", "memory"),
    (r"skills[/\\]", "skills"),
    (r"archive", "archive"),
]

# 重複排除設定
DEDUP_SIMILARITY_THRESHOLD = 0.85  # この類似度以上は重複とみなす
DEDUP_ENABLED = True

# 軽量カテゴリ分類パターン（LLM不要）
CATEGORY_PATTERNS = [
    ("error",      [r"エラー", r"失敗", r"error", r"fail", r"bug", r"exception", r"壊れ"]),
    ("lesson",     [r"教訓", r"学び", r"lesson", r"learned", r"次回", r"反省", r"改善"]),
    ("preference", [r"好み", r"設定", r"preference", r"config", r"ルール", r"方針"]),
    ("event",      [r"実装した", r"完了", r"リリース", r"deployed", r"fixed", r"merged", r"\d{4}-\d{2}-\d{2}"]),
    ("entity",     [r"アーキテクチャ", r"構造", r"API", r"エンドポイント", r"モデル", r"サーバー"]),
    ("pattern",    [r"パターン", r"テンプレ", r"pattern", r"template", r"ワークフロー", r"手順"]),
]

# GPU効率化設定
GPU_VRAM_FRACTION = 0.30      # VRAM使用量を30%に制限（bge-m3 2.6GB）
INDEX_BATCH_SIZE = 4           # インデックス構築時のバッチサイズ
INDEX_BATCH_SLEEP = 0.05       # バッチ間のsleep秒数（SD WebUI共存用）
SEARCH_BATCH_SIZE = 1          # 検索時は1件ずつ（即応答）
EMBEDDING_BATCH_SIZE = 4       # /v1/embeddings APIのバッチサイズ

# Directories to index. Set INDEX_PATHS (os.pathsep-separated) to your own
# folders of .md / text files. Defaults to ~/notes for a zero-config trial.
INDEX_PATHS = [
    p for p in os.environ.get("INDEX_PATHS", "").split(os.pathsep) if p.strip()
] or [os.path.expanduser("~/notes")]

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [embedding-search] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("embedding-search")

# --- memory-meta SQLiteデータベース ---
MEMORY_META_DB = os.path.join(os.path.dirname(__file__), "memory-meta.sqlite")

# パスベースのimportanceルール
# スキルマニュアル > 正しいやり方(lessons) > リソース > 記憶 > 失敗記録
# 失敗記録(errors/failures)をブーストすると「参考情報」として逆効果になるため除外
PATH_IMPORTANCE_RULES = [
    (r"skills[/\\]", 0.85),
    (r"lessons", 0.80),
    (r"resources", 0.70),
    (r"memory[/\\]", 0.60),
    # errors/failures stay at default (0.5) — do not boost.
]

# 忘却曲線パラメータ（Weibull減衰: exp(-(t/λ)^k)）
# k<1: 初期は緩やかに忘れ、後から急速に忘れる（人間の記憶に近い）
# k=1: 単純指数関数（従来）
DECAY_LAMBDA_DAYS = 14.0  # スケールパラメータ（特性寿命）
DECAY_K = 0.8             # 形状パラメータ（<1で初期忘却を緩やかに）
RELEVANCE_WEIGHT = 0.5
RECENCY_WEIGHT = 0.3
IMPORTANCE_WEIGHT = 0.2

# RRF（Reciprocal Rank Fusion）パラメータ
RRF_K = 60  # 融合定数（大きいほど下位ランクの影響が増える）

# 3層昇格閾値
TIER_THRESHOLDS = {
    "peripheral": 0,    # 初期状態
    "working": 3,       # 3回以上アクセス → Working
    "core": 10,         # 10回以上アクセス → Core
}
# Core記憶の減衰抑制係数（0.3 = 減衰を70%抑制）
CORE_DECAY_RESISTANCE = 0.3
WORKING_DECAY_RESISTANCE = 0.6


def _init_meta_db():
    """memory-meta.sqliteを初期化"""
    conn = sqlite3.connect(MEMORY_META_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunk_meta (
            chunk_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            importance REAL DEFAULT 0.5,
            access_count INTEGER DEFAULT 0,
            last_accessed TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            tier TEXT DEFAULT 'peripheral'
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_source ON chunk_meta(source)")
    # tier列が無い既存DBにはALTER TABLEで追加
    try:
        conn.execute("ALTER TABLE chunk_meta ADD COLUMN tier TEXT DEFAULT 'peripheral'")
    except sqlite3.OperationalError:
        pass  # 既に存在
    conn.commit()
    conn.close()
    log.info(f"Memory meta DB initialized: {MEMORY_META_DB}")


def _get_meta_db():
    """スレッドセーフなDB接続を取得"""
    conn = sqlite3.connect(MEMORY_META_DB, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _compute_importance_from_path(source: str) -> float:
    """ファイルパスからimportanceスコアを推定"""
    for pattern, score in PATH_IMPORTANCE_RULES:
        if re.search(pattern, source):
            return score
    return 0.5  # デフォルト


def _compute_decay(last_accessed: Optional[str], tier: str = "peripheral") -> float:
    """Weibull減衰に基づくrecencyスコアを計算。
    Weibull: exp(-(t/λ)^k)
    - k<1: 初期は緩やかに忘れ、後から加速（人間の忘却曲線に近い）
    - tier昇格で減衰抑制（Core記憶は忘れにくい）
    """
    if not last_accessed:
        return 0.5
    try:
        last = datetime.fromisoformat(last_accessed.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        days = max((now - last).total_seconds() / 86400, 0.001)

        # Weibull減衰
        raw_decay = math.exp(-((days / DECAY_LAMBDA_DAYS) ** DECAY_K))

        # tier別の減衰抑制
        if tier == "core":
            return raw_decay * (1 - CORE_DECAY_RESISTANCE) + CORE_DECAY_RESISTANCE
        elif tier == "working":
            return raw_decay * (1 - WORKING_DECAY_RESISTANCE) + WORKING_DECAY_RESISTANCE
        return raw_decay
    except (ValueError, TypeError):
        return 0.5


def _compute_tier(access_count: int, importance: float) -> str:
    """アクセス回数とimportanceから記憶層を判定"""
    # 高importance（0.8+）は即Working昇格
    if importance >= 0.8 and access_count >= 1:
        if access_count >= TIER_THRESHOLDS["core"]:
            return "core"
        return "working"
    if access_count >= TIER_THRESHOLDS["core"]:
        return "core"
    if access_count >= TIER_THRESHOLDS["working"]:
        return "working"
    return "peripheral"


def _record_access(chunk_ids: list[int]):
    """検索結果のチャンクにアクセス記録を追加し、tier昇格を判定"""
    if not chunk_ids:
        return
    try:
        conn = _get_meta_db()
        now = datetime.now(timezone.utc).isoformat()
        promoted = []
        for cid in chunk_ids:
            chunk_key = str(cid)
            conn.execute("""
                INSERT INTO chunk_meta (chunk_id, source, last_accessed, access_count, tier)
                VALUES (?, '', ?, 1, 'peripheral')
                ON CONFLICT(chunk_id) DO UPDATE SET
                    last_accessed = ?,
                    access_count = access_count + 1
            """, (chunk_key, now, now))

            # tier昇格チェック
            row = conn.execute(
                "SELECT access_count, importance, tier FROM chunk_meta WHERE chunk_id = ?",
                (chunk_key,)
            ).fetchone()
            if row:
                new_tier = _compute_tier(row["access_count"], row["importance"])
                if new_tier != row["tier"]:
                    conn.execute(
                        "UPDATE chunk_meta SET tier = ? WHERE chunk_id = ?",
                        (new_tier, chunk_key)
                    )
                    promoted.append((chunk_key, row["tier"], new_tier))

        conn.commit()
        conn.close()
        if promoted:
            for cid, old, new in promoted:
                log.info(f"  [tier] chunk {cid}: {old} → {new}")
    except Exception as e:
        log.warning(f"Failed to record access: {e}")


def _get_chunk_meta(chunk_ids: list[int]) -> dict:
    """複数チャンクのメタデータを一括取得"""
    if not chunk_ids:
        return {}
    try:
        conn = _get_meta_db()
        placeholders = ",".join("?" for _ in chunk_ids)
        keys = [str(cid) for cid in chunk_ids]
        rows = conn.execute(
            f"SELECT chunk_id, importance, access_count, last_accessed, tier FROM chunk_meta WHERE chunk_id IN ({placeholders})",
            keys
        ).fetchall()
        conn.close()
        return {row["chunk_id"]: dict(row) for row in rows}
    except Exception as e:
        log.warning(f"Failed to get chunk meta: {e}")
        return {}


# --- インデックス永続化パス ---
INDEX_CACHE_DIR = os.path.join(os.path.dirname(__file__), "index-cache")
FAISS_INDEX_PATH = os.path.join(INDEX_CACHE_DIR, "faiss.index")
CHUNKS_PATH = os.path.join(INDEX_CACHE_DIR, "chunks.json")
BM25_PATH = os.path.join(INDEX_CACHE_DIR, "bm25.pkl")
HASHES_PATH = os.path.join(INDEX_CACHE_DIR, "file_hashes.json")

# --- グローバル状態 ---
app = FastAPI(title="Embedding Search Server", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

reranker_model = None  # CrossEncoder（遅延ロード）
reranker_lock = threading.Lock()  # リランカーGPU排他制御

# --- Dynamic VRAM着想: LazyModelManager ---
# ComfyUI Dynamic VRAMの「必要な時だけ物理メモリを割り当て、アイドル時に解放」を
# SentenceTransformerモデルに適用。常時GPUに載せず、検索時だけロード→アイドル後に解放
class LazyModelManager:
    """Dynamic VRAM方式のモデルマネージャ。アイドル時にGPU VRAMを解放する。"""

    def __init__(self, model_name, idle_timeout=300):
        self._model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()
        self._idle_timeout = idle_timeout  # 秒
        self._last_used = 0
        self._unload_timer = None
        self._load_count = 0
        self._encode_count = 0

    def _load(self):
        """モデルをGPUにロード（Just-in-Time）"""
        if self._model is not None:
            return
        start = time.time()
        log.info(f"[LazyModel] Loading {self._model_name} to {self._device}...")
        model_kwargs = {}
        if self._device == "cuda":
            model_kwargs["dtype"] = torch.float16
        try:
            self._model = SentenceTransformer(
                self._model_name, device=self._device, model_kwargs=model_kwargs
            )
        except torch.cuda.OutOfMemoryError:
            log.warning("[LazyModel] GPU OOM, falling back to CPU")
            self._device = "cpu"
            self._model = SentenceTransformer(self._model_name, device="cpu")
        self._load_count += 1
        elapsed = int((time.time() - start) * 1000)
        log.info(f"[LazyModel] Loaded in {elapsed}ms (load #{self._load_count})")

    def _schedule_unload(self):
        """アイドルタイマーをリセット。timeout後にVRAMから解放"""
        if self._unload_timer:
            self._unload_timer.cancel()
        self._unload_timer = threading.Timer(self._idle_timeout, self._unload)
        self._unload_timer.daemon = True
        self._unload_timer.start()

    def _unload(self):
        """モデルをGPU/RAMから解放"""
        with self._lock:
            if self._model is None:
                return
            log.info(f"[LazyModel] Unloading after {self._idle_timeout}s idle (encoded {self._encode_count} batches)")
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc; gc.collect()
            log.info("[LazyModel] VRAM released")

    def encode(self, texts, **kwargs):
        """model.encode()のラッパー。必要時にロード、使用後にアイドルタイマー開始"""
        with self._lock:
            self._load()
            self._last_used = time.time()
            self._encode_count += 1
            result = self._model.encode(texts, **kwargs)
            self._schedule_unload()
            return result

    @property
    def is_loaded(self):
        return self._model is not None

    @property
    def device(self):
        return self._device

    @device.setter
    def device(self, value):
        self._device = value

    def force_load(self):
        """明示的にロード（起動時用）"""
        with self._lock:
            self._load()
            self._schedule_unload()

    def stats(self):
        return {
            "loaded": self.is_loaded,
            "device": self._device,
            "load_count": self._load_count,
            "encode_count": self._encode_count,
            "idle_timeout": self._idle_timeout,
        }

class DynamicVRAMManager:
    """
    Dynamic VRAM方式のレイヤー単位GPU管理。
    ComfyUIのカスタムCUDAアロケータをPyTorchフック(register_forward_pre_hook)で再現。

    原理:
    1. モデル全体をCPU RAMに保持（仮想アドレス空間予約に相当）
    2. forward時にそのレイヤーだけGPUに移動（fault-in）
    3. forward完了後にCPUに戻す（fault-out）
    4. 常時GPUに載るのは1レイヤーだけ → VRAM使用量 = 最大レイヤーサイズのみ

    SentenceTransformer (bge-m3 ~560MB) の場合:
    - 従来: 560MB常時VRAM占有
    - Dynamic VRAM: ~50MB（最大レイヤー分だけ）
    """

    def __init__(self, model_name, idle_timeout=300, layer_offload=True):
        self._model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self._target_device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()
        self._idle_timeout = idle_timeout
        self._unload_timer = None
        self._load_count = 0
        self._encode_count = 0
        self._layer_offload = layer_offload and self._target_device == "cuda"
        self._hooks = []

    def _attach_layer_hooks(self):
        """各レイヤーにforward_pre_hook/forward_hookを登録。Just-in-Time GPU移動。"""
        if not self._layer_offload or self._model is None:
            return

        self._detach_hooks()

        # SentenceTransformerの内部: model[0] = Transformer, model[1] = Pooling
        # Transformer内のencoder.layerが個別レイヤー
        transformer = None
        for module in self._model.modules():
            if hasattr(module, 'encoder') and hasattr(module.encoder, 'layer'):
                transformer = module
                break

        if transformer is None:
            log.warning("[DynamicVRAM] encoder.layer not found, falling back to full-model mode")
            self._layer_offload = False
            self._model.to(self._target_device)
            return

        # embeddings層は常時GPU（入力処理に必要）
        if hasattr(transformer, 'embeddings'):
            transformer.embeddings.to(self._target_device)

        # 各encoder layerにhookを登録
        for i, layer in enumerate(transformer.encoder.layer):
            layer.to('cpu')  # 初期状態はCPU

            # forward前: CPUからGPUに移動
            def pre_hook(module, args, layer_idx=i):
                module.to(self._target_device)
                # 入力テンソルもGPUに移動
                moved = []
                for a in args:
                    if isinstance(a, torch.Tensor) and a.device.type == 'cpu':
                        moved.append(a.to(self._target_device))
                    else:
                        moved.append(a)
                return tuple(moved) if moved else None

            # forward後: GPUからCPUに戻す
            def post_hook(module, args, output, layer_idx=i):
                module.to('cpu')
                if self._target_device == "cuda":
                    torch.cuda.empty_cache()

            h1 = layer.register_forward_pre_hook(pre_hook)
            h2 = layer.register_forward_hook(post_hook)
            self._hooks.extend([h1, h2])

        # pooling層とfinal layerは常時GPU
        if hasattr(transformer, 'pooler'):
            transformer.pooler.to(self._target_device)

        log.info(f"[DynamicVRAM] {len(transformer.encoder.layer)} layer hooks attached. "
                 f"VRAM usage: ~{self._estimate_layer_vram(transformer)}MB (vs full model)")

    def _estimate_layer_vram(self, transformer):
        """最大レイヤーのパラメータサイズを推定"""
        max_params = 0
        for layer in transformer.encoder.layer:
            params = sum(p.numel() * p.element_size() for p in layer.parameters())
            max_params = max(max_params, params)
        # embeddings + 1 layer + overhead
        embed_params = sum(p.numel() * p.element_size() for p in transformer.embeddings.parameters()) if hasattr(transformer, 'embeddings') else 0
        return int((max_params + embed_params) / 1024 / 1024)

    def _detach_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _load(self):
        if self._model is not None:
            return
        start = time.time()
        log.info(f"[DynamicVRAM] Loading {self._model_name}...")

        # まずCPUにロード（float16でメモリ削減: 5.4GB→2.7GB）
        try:
            self._model = SentenceTransformer(
                self._model_name, device='cpu',
                model_kwargs={"torch_dtype": torch.float16}
            )
        except Exception as e:
            log.error(f"[DynamicVRAM] Load failed: {e}")
            return

        self._load_count += 1
        elapsed = int((time.time() - start) * 1000)

        if self._layer_offload:
            # レイヤー単位のhookを登録
            self._attach_layer_hooks()
            log.info(f"[DynamicVRAM] Loaded in {elapsed}ms (layer-offload mode, load #{self._load_count})")
        else:
            # フォールバック: 全体をGPUに
            try:
                model_kwargs = {"dtype": torch.float16} if self._target_device == "cuda" else {}
                self._model.to(self._target_device)
                log.info(f"[DynamicVRAM] Loaded in {elapsed}ms (full-model mode on {self._target_device})")
            except torch.cuda.OutOfMemoryError:
                log.warning("[DynamicVRAM] GPU OOM, staying on CPU")
                self._target_device = "cpu"

    def _schedule_unload(self):
        if self._unload_timer:
            self._unload_timer.cancel()
        self._unload_timer = threading.Timer(self._idle_timeout, self._unload)
        self._unload_timer.daemon = True
        self._unload_timer.start()

    def _unload(self):
        with self._lock:
            if self._model is None:
                return
            log.info(f"[DynamicVRAM] Unloading after {self._idle_timeout}s idle")
            self._detach_hooks()
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc; gc.collect()
            log.info("[DynamicVRAM] All memory released")

    def encode(self, texts, **kwargs):
        with self._lock:
            self._load()
            self._encode_count += 1
            result = self._model.encode(texts, **kwargs)
            self._schedule_unload()
            return result

    @property
    def is_loaded(self):
        return self._model is not None

    @property
    def device(self):
        return self._target_device

    @device.setter
    def device(self, value):
        self._target_device = value
        if value != "cuda":
            self._layer_offload = False

    def force_load(self):
        with self._lock:
            self._load()
            self._schedule_unload()

    def stats(self):
        return {
            "loaded": self.is_loaded,
            "device": self._target_device,
            "layer_offload": self._layer_offload,
            "hooks": len(self._hooks),
            "load_count": self._load_count,
            "encode_count": self._encode_count,
            "idle_timeout": self._idle_timeout,
        }

# LazyModelManagerは削除。DynamicVRAMManagerに統合
model = DynamicVRAMManager(MODEL_NAME, idle_timeout=60, layer_offload=True)
faiss_index: Optional[faiss.IndexFlatIP] = None
bm25_index: Optional[BM25Okapi] = None
chunks: list[dict] = []  # {"text": str, "source": str, "section": str, "scope": str}
index_lock = threading.Lock()
encode_lock = threading.Lock()  # GPU encode排他制御（検索とインデックスの同時実行防止）
_search_pending = threading.Event()  # 検索リクエストが待機中かどうか（再構築を一時停止させる）
file_hashes: dict[str, str] = {}  # ファイルパス→contentハッシュ（差分更新用）
server_state = {
    "model_loaded": False,
    "index_built": False,
    "total_chunks": 0,
    "total_files": 0,
    "index_build_time_ms": 0,
    "last_rebuild": None,
    "device": "unknown",
    "indexing_in_progress": False,
    "gpu_vram_fraction": GPU_VRAM_FRACTION,
    "graph_built": False,
    "graph_files": 0,
}

# Obsidian vault paths for wikilink graph expansion. Set OBSIDIAN_PATHS
# (os.pathsep-separated); defaults to the indexed paths above.
OBSIDIAN_PATHS = [
    p for p in os.environ.get("OBSIDIAN_PATHS", "").split(os.pathsep) if p.strip()
] or INDEX_PATHS

obsidian_graph: Optional[ObsidianGraph] = None

# Reflection自動トリガー状態
reflection_state = {
    "accumulated_importance": 0.0,
    "threshold": 5.0,          # 閾値: 累積importance >= 5.0でトリガー
    "min_interval_minutes": 60, # 最低間隔: 60分
    "max_daily": 3,             # 1日最大3回
    "last_triggered": None,
    "daily_count": 0,
    "daily_date": None,
}
reflection_lock = threading.Lock()

# --- 認証 ---
def verify_auth(authorization: Optional[str] = Header(None)):
    if authorization != f"Bearer {AUTH_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid authorization token")


# --- Contextual Retrieval: チャンクにコンテキスト情報を付与 ---
def _extract_yaml_frontmatter(text: str) -> dict:
    """YAMLフロントマターを抽出"""
    if not text.startswith("---"):
        return {}
    end = text.find("---", 3)
    if end < 0:
        return {}
    try:
        import yaml
        return yaml.safe_load(text[3:end]) or {}
    except Exception:
        # yamlモジュールがない場合は簡易パース
        fm = {}
        for line in text[3:end].split("\n"):
            if ":" in line:
                key, _, val = line.partition(":")
                fm[key.strip()] = val.strip()
        return fm


def generate_contextual_prefix(chunk: dict, source: str, all_sections: list[str], chunk_idx: int, frontmatter: dict) -> str:
    """チャンクにコンテキスト情報を機械的に付与（LLM不使用の軽量方式）"""
    parts = []

    # ファイル名
    filename = Path(source).stem
    parts.append(f"[File: {filename}]")

    # セクション名
    section = chunk.get("section", "")
    if section and section != "top":
        parts.append(f"[Section: {section}]")

    # YAMLカテゴリ/タグ
    if frontmatter:
        if "category" in frontmatter:
            parts.append(f"[Category: {frontmatter['category']}]")
        if "tags" in frontmatter:
            tags = frontmatter["tags"]
            if isinstance(tags, list):
                parts.append(f"[Tags: {', '.join(str(t) for t in tags[:5])}]")
            elif isinstance(tags, str):
                parts.append(f"[Tags: {tags}]")

    # 前後セクション名（コンテキスト）
    if chunk_idx > 0 and chunk_idx - 1 < len(all_sections):
        prev_sec = all_sections[chunk_idx - 1]
        if prev_sec and prev_sec != "top":
            parts.append(f"[After: {prev_sec}]")
    if chunk_idx + 1 < len(all_sections):
        next_sec = all_sections[chunk_idx + 1]
        if next_sec and next_sec != "top":
            parts.append(f"[Before: {next_sec}]")

    return " ".join(parts)


# --- チャンク分割 ---
def split_markdown_chunks(text: str, source: str) -> list[dict]:
    """Markdownをヘッダーで分割し、チャンクリストを返す"""
    result = []
    current_section = "top"
    current_lines = []

    for line in text.split("\n"):
        header_match = re.match(r"^(#{1,3})\s+(.+)", line)
        if header_match:
            # 前のセクションを保存
            chunk_text = "\n".join(current_lines).strip()
            if len(chunk_text) >= MIN_CHUNK_CHARS:
                # 長すぎるチャンクを分割
                for sub_chunk in _split_long_chunk(chunk_text, MAX_CHUNK_CHARS):
                    result.append({
                        "text": sub_chunk,
                        "source": source,
                        "section": current_section,
                    })
            current_section = header_match.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    # 最後のセクション
    chunk_text = "\n".join(current_lines).strip()
    if len(chunk_text) >= MIN_CHUNK_CHARS:
        for sub_chunk in _split_long_chunk(chunk_text, MAX_CHUNK_CHARS):
            result.append({
                "text": sub_chunk,
                "source": source,
                "section": current_section,
            })

    return result


def _split_long_chunk(text: str, max_chars: int) -> list[str]:
    """長いチャンクを段落境界で分割"""
    if len(text) <= max_chars:
        return [text]

    parts = []
    current = ""
    for para in text.split("\n\n"):
        if len(current) + len(para) + 2 > max_chars and current:
            parts.append(current.strip())
            current = para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        parts.append(current.strip())

    return [p for p in parts if len(p) >= MIN_CHUNK_CHARS]


def _tokenize_japanese(text: str) -> list[str]:
    """日本語テキストの簡易トークナイズ（文字bigram + 英単語）"""
    tokens = []
    # 英単語
    tokens.extend(re.findall(r'[a-zA-Z_]\w+', text.lower()))
    # 日本語文字のbigram
    jp_chars = re.findall(r'[\u3040-\u9fff]', text)
    for i in range(len(jp_chars) - 1):
        tokens.append(jp_chars[i] + jp_chars[i + 1])
    # 単体日本語文字も追加（短いクエリ用）
    tokens.extend(jp_chars)
    return tokens


def _compute_scope(source: str) -> str:
    """ファイルパスからスコープを推定"""
    for pattern, scope in SCOPE_PATH_RULES:
        if re.search(pattern, source):
            return scope
    return "general"


# --- 闇鍋防止フィルタ ---
_STALE_PATH_PATTERNS = [
    re.compile(r"archive[/\\]daily-raw[/\\]", re.IGNORECASE),
    re.compile(r"archive[/\\]daily[/\\]", re.IGNORECASE),
    re.compile(r"archive[/\\]lessons-raw[/\\]", re.IGNORECASE),
]
_KEEP_PATTERNS = [
    re.compile(r"skills[/\\]", re.IGNORECASE),
    re.compile(r"lessons[/\\]", re.IGNORECASE),
]

def _should_skip_stale_file(fpath: str) -> bool:
    """古い日次ログ・アーカイブをインデックスから除外。
    510ファイルの闇鍋問題を解消する。"""
    # Skills and lessons are always indexed (except bare community skill packs — below).
    if any(p.search(fpath) for p in _KEEP_PATTERNS):
        # Skip skill packs that are just a SKILL.md (downloaded community skills).
        if re.search(r"skills[/\\]", fpath) and fpath.endswith("SKILL.md"):
            skill_dir = os.path.dirname(fpath)
            try:
                siblings = os.listdir(skill_dir)
                # Only SKILL.md + JSON, no code files (.py/.js/.sh...) => a bare community skill pack
                code_files = [f for f in siblings if re.search(r"\.(py|js|sh|bat|ps1|ts)$", f)]
                has_category_custom = False
                try:
                    with open(fpath, "r", encoding="utf-8", errors="replace") as sf:
                        head = sf.read(500)
                        has_category_custom = "category: custom" in head
                except Exception:
                    pass
                if not code_files and not has_category_custom:
                    return True  # bare community skill pack -> skip
            except Exception:
                pass
        return False
    # 古いパスパターンは除外
    if any(p.search(fpath) for p in _STALE_PATH_PATTERNS):
        return True
    # 30日以上前の日付付きファイルは除外
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", fpath)
    if date_match:
        try:
            file_date = datetime.strptime(date_match.group(1), "%Y-%m-%d")
            days_ago = (datetime.now() - file_date).days
            if days_ago > 30:
                return True
        except ValueError:
            pass
    return False


# --- ファイル走査 ---
def _file_content_hash(content: str) -> str:
    """ファイル内容のハッシュ（差分検出用）"""
    return hashlib.md5(content.encode("utf-8", errors="replace")).hexdigest()


def scan_files() -> tuple[list[dict], dict[str, str]]:
    """全対象パスからMarkdown/JSONLファイルを走査しチャンクに分割。
    Returns: (chunks, new_file_hashes)"""
    all_chunks = []
    new_hashes = {}
    file_count = 0

    for base_path in INDEX_PATHS:
        base = Path(base_path)
        if not base.exists():
            log.warning(f"Path not found: {base_path}")
            continue

        # .md ファイル
        for md_file in base.rglob("*.md"):
            try:
                fpath = str(md_file)
                # 闇鍋防止: 古い日次ログ・アーカイブはインデックスしない
                if _should_skip_stale_file(fpath):
                    continue
                text = md_file.read_text(encoding="utf-8", errors="replace")
                new_hashes[fpath] = _file_content_hash(text)
                file_chunks = split_markdown_chunks(text, fpath)

                # スコープ + Contextual Retrieval: prefixを付与
                scope = _compute_scope(fpath)
                frontmatter = _extract_yaml_frontmatter(text)
                all_sections = [c["section"] for c in file_chunks]
                for idx, chunk in enumerate(file_chunks):
                    chunk["scope"] = scope
                    prefix = generate_contextual_prefix(chunk, fpath, all_sections, idx, frontmatter)
                    if prefix:
                        chunk["contextual_prefix"] = prefix
                        chunk["text"] = f"{prefix}\n{chunk['text']}"

                all_chunks.extend(file_chunks)
                file_count += 1
            except Exception as e:
                log.warning(f"Error reading {md_file}: {e}")

        # .jsonl files (one JSON record per line, each with a "text" field)
        for jsonl_file in base.rglob("*.jsonl"):
            try:
                jfpath = str(jsonl_file)
                if _should_skip_stale_file(jfpath):
                    continue
                with open(jsonl_file, "r", encoding="utf-8") as f:
                    content = f.read()
                fpath = str(jsonl_file)
                new_hashes[fpath] = _file_content_hash(content)
                for line in content.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        text = rec.get("text", "")
                        if len(text) >= MIN_CHUNK_CHARS:
                            all_chunks.append({
                                "text": text,
                                "source": fpath,
                                "section": rec.get("type", "record"),
                                "scope": _compute_scope(fpath),
                            })
                    except json.JSONDecodeError:
                        continue
                file_count += 1
            except Exception as e:
                log.warning(f"Error reading {jsonl_file}: {e}")

    log.info(f"Scanned {file_count} files → {len(all_chunks)} chunks")
    return all_chunks, new_hashes


# --- クロスエンコーダリランキング ---
def _load_reranker():
    """bge-reranker-v2-m3を遅延ロード（初回呼び出し時のみ）"""
    global reranker_model
    if reranker_model is not None:
        return reranker_model

    with reranker_lock:
        if reranker_model is not None:
            return reranker_model
        try:
            from sentence_transformers import CrossEncoder
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log.info(f"Loading reranker {RERANKER_MODEL_NAME} on {device}...")
            start = time.time()
            reranker_model = CrossEncoder(
                RERANKER_MODEL_NAME,
                device=device,
                max_length=512,
            )
            elapsed = int((time.time() - start) * 1000)
            log.info(f"Reranker loaded in {elapsed}ms on {device}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return reranker_model
        except Exception as e:
            log.error(f"Reranker load failed: {e}")
            return None


def _rerank(query: str, candidates: list[dict], top_n: int = RERANKER_TOP_N) -> list[dict]:
    """クロスエンコーダで候補をリランキング。
    GPU OOMセーフ: 失敗時は元のスコア順をそのまま返す。"""
    if not RERANKER_ENABLED or not candidates:
        return candidates

    reranker = _load_reranker()
    if reranker is None:
        return candidates

    # 上位N件のみリランキング（それ以降は元スコアのまま）
    to_rerank = candidates[:top_n]
    rest = candidates[top_n:]

    try:
        # クエリ-ドキュメントペアを構築
        pairs = [(query, c["text"][:512]) for c in to_rerank]

        t_start = time.time()
        with reranker_lock:
            scores = reranker.predict(pairs, batch_size=4, show_progress_bar=False)
        t_ms = int((time.time() - t_start) * 1000)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # スコアを0-1に正規化（sigmoid風）
        scores = np.array(scores, dtype=np.float32)
        # bge-rerankerは生のlogitを返すのでsigmoidで正規化
        rerank_scores = 1.0 / (1.0 + np.exp(-scores))

        # 元スコアとブレンド
        for i, c in enumerate(to_rerank):
            original = c["score"]
            reranked = float(rerank_scores[i])
            c["rerank_score"] = round(reranked, 4)
            c["score"] = round(RERANKER_WEIGHT * reranked + (1 - RERANKER_WEIGHT) * original, 4)

        # リランク後再ソート
        to_rerank.sort(key=lambda x: x["score"], reverse=True)
        log.info(f"  [rerank] {len(pairs)} pairs in {t_ms}ms")

        return to_rerank + rest

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        log.warning(f"Reranker OOM/error, skipping: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return candidates


def _apply_mmr(results: list[dict], query_emb: np.ndarray, top_k: int, lambda_param: float = MMR_LAMBDA) -> list[dict]:
    """MMR（Maximal Marginal Relevance）で多様性を確保。
    類似度が高すぎる結果を除外し、情報の多様性を高める。
    MMR(d) = λ * sim(d, query) - (1-λ) * max(sim(d, selected))
    """
    if not MMR_ENABLED or len(results) <= top_k or query_emb is None:
        return results[:top_k]

    # 結果のテキストをエンコード（リランク済みの上位のみ）
    try:
        texts = [r["text"][:512] for r in results]
        with encode_lock:
            doc_embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        doc_embs = np.array(doc_embs, dtype=np.float32)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        log.warning(f"MMR encoding failed, returning top-k: {e}")
        return results[:top_k]

    query_emb = query_emb.flatten()

    # クエリとの類似度
    query_sims = doc_embs @ query_emb

    selected_indices = []
    remaining = list(range(len(results)))

    for _ in range(min(top_k, len(results))):
        if not remaining:
            break

        best_idx = None
        best_mmr = -float('inf')

        for idx in remaining:
            # クエリとの関連性
            relevance = float(query_sims[idx])

            # 既選択との最大類似度
            max_sim = 0.0
            if selected_indices:
                selected_embs = doc_embs[selected_indices]
                sims = selected_embs @ doc_embs[idx]
                max_sim = float(np.max(sims))

            mmr = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx

        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

    return [results[i] for i in selected_indices]


# --- GPU安全エンコード ---
def _safe_encode(texts: list[str], batch_size: int = INDEX_BATCH_SIZE, throttle: bool = True) -> np.ndarray:
    """GPU OOMセーフなエンコード。バッチ間にsleepを入れてGPU占有を抑制。
    画像生成中でもフリーズしないよう、小バッチ + キャッシュ解放 + OOMフォールバック。"""
    all_embs = []
    total = len(texts)

    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        try:
            with encode_lock:
                embs = model.encode(
                    batch,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
            all_embs.append(np.array(embs, dtype=np.float32))

            # GPU メモリ解放
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # スロットル: バッチ間にsleepを入れてGPU独占を防止
            # 検索リクエストが待機中なら長めにyieldして検索を優先
            if throttle and i + batch_size < total:
                if _search_pending.is_set():
                    time.sleep(2.0)  # 検索が完了するまで十分な時間を譲る
                    _search_pending.clear()
                else:
                    time.sleep(INDEX_BATCH_SLEEP)

        except torch.cuda.OutOfMemoryError:
            log.warning(f"GPU OOM at batch {i//batch_size}, falling back to CPU for this batch")
            torch.cuda.empty_cache()
            # CPU フォールバック
            with encode_lock:
                cpu_embs = model.encode(
                    batch,
                    batch_size=1,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    device="cpu",
                )
            all_embs.append(np.array(cpu_embs, dtype=np.float32))
            time.sleep(0.1)

        if (i // batch_size) % 50 == 0 and i > 0:
            log.info(f"  Encoded {i}/{total} chunks...")

    return np.vstack(all_embs) if all_embs else np.array([], dtype=np.float32)


# --- インデックス永続化 ---
def _save_index_cache(faiss_idx, chunk_list, hash_dict, bm25_idx):
    """FAISS + chunks + hashes + BM25をディスクに保存"""
    try:
        os.makedirs(INDEX_CACHE_DIR, exist_ok=True)
        faiss.write_index(faiss_idx, FAISS_INDEX_PATH)
        with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
            json.dump(chunk_list, f, ensure_ascii=False)
        with open(HASHES_PATH, "w", encoding="utf-8") as f:
            json.dump(hash_dict, f, ensure_ascii=False)
        with open(BM25_PATH, "wb") as f:
            pickle.dump(bm25_idx, f)
        log.info(f"Index cache saved: {len(chunk_list)} chunks → {INDEX_CACHE_DIR}")
    except Exception as e:
        log.warning(f"Failed to save index cache: {e}")


def _load_index_cache() -> bool:
    """ディスクからインデックスキャッシュをロード。成功時True。"""
    global faiss_index, bm25_index, chunks, file_hashes

    if not all(os.path.exists(p) for p in [FAISS_INDEX_PATH, CHUNKS_PATH, HASHES_PATH, BM25_PATH]):
        log.info("No index cache found, will build from scratch")
        return False

    try:
        start = time.time()

        # FAISS (memory-mapped: Dynamic VRAM着想。全体をRAMにロードせず必要部分だけ読む)
        loaded_faiss = faiss.read_index(FAISS_INDEX_PATH, faiss.IO_FLAG_MMAP)
        # IVFインデックスの場合、nprobeを復元
        if hasattr(loaded_faiss, 'nprobe'):
            loaded_faiss.nprobe = max(4, loaded_faiss.nlist // 8)
            log.info(f"IVF index loaded: nlist={loaded_faiss.nlist}, nprobe={loaded_faiss.nprobe}")

        # chunks
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            loaded_chunks = json.load(f)

        # hashes
        with open(HASHES_PATH, "r", encoding="utf-8") as f:
            loaded_hashes = json.load(f)

        # BM25
        with open(BM25_PATH, "rb") as f:
            loaded_bm25 = pickle.load(f)

        # 整合性チェック: FAISSのベクトル数とchunks数が一致するか
        if loaded_faiss.ntotal != len(loaded_chunks):
            log.warning(f"Index cache inconsistent: FAISS={loaded_faiss.ntotal} vs chunks={len(loaded_chunks)}")
            return False

        elapsed_ms = int((time.time() - start) * 1000)

        with index_lock:
            faiss_index = loaded_faiss
            chunks = loaded_chunks
            file_hashes = loaded_hashes
            bm25_index = loaded_bm25
            server_state["index_built"] = True
            server_state["total_chunks"] = len(chunks)
            server_state["total_files"] = len(set(c["source"] for c in chunks))
            server_state["index_build_time_ms"] = elapsed_ms
            server_state["last_rebuild"] = "cache"

        log.info(f"Index loaded from cache: {len(chunks)} chunks in {elapsed_ms}ms")
        return True

    except Exception as e:
        log.warning(f"Failed to load index cache: {e}")
        return False


# --- インデックス構築 ---
def build_index(force: bool = False):
    """FAISSベクトルインデックスとBM25インデックスを構築。
    差分検出: ファイル内容が変わっていなければスキップ（forceで無視）。
    スロットルド: 小バッチでGPU占有を抑制。"""
    global faiss_index, bm25_index, chunks, file_hashes

    if model is None:
        log.error("Model not loaded, cannot build index")
        return

    if server_state.get("indexing_in_progress"):
        log.info("Index build already in progress, skipping")
        return

    server_state["indexing_in_progress"] = True
    start = time.time()

    try:
        new_chunks, new_hashes = scan_files()
        if not new_chunks:
            log.warning("No chunks found, index is empty")
            return

        # 差分チェック（forceでない場合、変更がなければスキップ）
        if not force and file_hashes and new_hashes == file_hashes:
            log.info("No file changes detected, skipping rebuild")
            return

        changed_files = 0
        if file_hashes:
            for fpath, h in new_hashes.items():
                if file_hashes.get(fpath) != h:
                    changed_files += 1
            new_files = len(new_hashes) - len(file_hashes)
            log.info(f"Detected {changed_files} changed, {max(0, new_files)} new files")
        else:
            log.info("Initial index build (no previous hashes)")

        texts = [c["text"] for c in new_chunks]

        # ベクトルインデックス（FAISS）— スロットルドエンコード
        log.info(f"Encoding {len(texts)} chunks with bge-m3 (throttled, batch={INDEX_BATCH_SIZE})...")
        embeddings = _safe_encode(texts, batch_size=INDEX_BATCH_SIZE, throttle=True)

        if embeddings.size == 0:
            log.error("No embeddings generated")
            return

        dim = embeddings.shape[1]
        n_vectors = embeddings.shape[0]

        # IVFインデックス: Flash-KMeansでクラスタ中心を高速計算
        IVF_THRESHOLD = 5000  # これ以上ならIVF、以下ならFlat
        if n_vectors >= IVF_THRESHOLD:
            import math
            nlist = max(16, min(256, int(math.sqrt(n_vectors))))
            log.info(f"Building IVF index: {n_vectors} vectors, {nlist} clusters, dim={dim}")

            # Flash-KMeans(GPU) → FAISS CPU K-meansフォールバック
            # Flash-KMeans: 5ms(warm)/222ms(cold) vs FAISS CPU: 331ms
            # ただしSD WebUI画像生成中はVRAM不足で遅くなるためタイムアウト付き
            centroids_np = None
            try:
                import torch
                from flash_kmeans import FlashKMeans
                free_vram = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
                if free_vram > 500 * 1024 * 1024:  # 500MB以上空きがあれば試行
                    t_km = time.time()
                    emb_tensor = torch.from_numpy(embeddings).cuda().half()
                    fkm = FlashKMeans(d=dim, k=nlist, niter=20)
                    fkm.fit(emb_tensor)
                    centroids_np = fkm.centroids_b[0].float().cpu().numpy()
                    faiss.normalize_L2(centroids_np)
                    km_ms = int((time.time() - t_km) * 1000)
                    log.info(f"Flash-KMeans done: {km_ms}ms ({nlist} clusters)")
                    del emb_tensor
                    torch.cuda.empty_cache()
                else:
                    log.info(f"VRAM insufficient ({free_vram//1024//1024}MB free), skipping Flash-KMeans")
            except Exception as e:
                log.warning(f"Flash-KMeans failed ({e}), using FAISS CPU")

            t_km = time.time()
            quantizer = faiss.IndexFlatIP(dim)
            new_faiss_index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            if centroids_np is not None:
                quantizer.add(centroids_np)
                new_faiss_index.is_trained = True
            else:
                new_faiss_index.train(embeddings)
            km_ms = int((time.time() - t_km) * 1000)
            log.info(f"IVF train done: {km_ms}ms")

            new_faiss_index.add(embeddings)
            new_faiss_index.nprobe = max(4, nlist // 8)
            log.info(f"IVF index built: nlist={nlist}, nprobe={new_faiss_index.nprobe}")
        else:
            log.info(f"Using Flat index: {n_vectors} vectors (below threshold {IVF_THRESHOLD})")
            new_faiss_index = faiss.IndexFlatIP(dim)
            new_faiss_index.add(embeddings)

        # BM25インデックス
        log.info("Building BM25 index...")
        tokenized = [_tokenize_japanese(t) for t in texts]
        new_bm25_index = BM25Okapi(tokenized)

        elapsed_ms = int((time.time() - start) * 1000)

        with index_lock:
            chunks = new_chunks
            faiss_index = new_faiss_index
            bm25_index = new_bm25_index
            file_hashes = new_hashes
            server_state["index_built"] = True
            server_state["total_chunks"] = len(chunks)
            server_state["total_files"] = len(set(c["source"] for c in chunks))
            server_state["index_build_time_ms"] = elapsed_ms
            server_state["last_rebuild"] = datetime.now().isoformat()

        # 構築後にGPUメモリ解放
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        log.info(f"Index built: {len(chunks)} chunks, {dim}d, {elapsed_ms}ms")

        # インデックスをディスクに永続化（次回起動時の高速ロード用）
        _save_index_cache(new_faiss_index, new_chunks, new_hashes, new_bm25_index)

    except Exception as e:
        log.error(f"Index build failed: {e}")
    finally:
        server_state["indexing_in_progress"] = False


# --- ハイブリッド検索 ---
def hybrid_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    hybrid_alpha: float = DEFAULT_HYBRID_ALPHA,
    scope: Optional[str] = None,
) -> list[dict]:
    """FAISS + BM25 + RRF + CrossEncoder + MMR ハイブリッド検索。
    パイプライン: RRF融合 → Weibull decay → クロスエンコーダリランク → MMR多様性
    GPU OOMセーフ: encode失敗時はBM25のみで結果を返す。"""
    if not chunks or faiss_index is None or bm25_index is None:
        return []

    t0 = time.time()
    n = len(chunks)

    # ベクトル検索（GPU OOMセーフ）
    vec_scores = np.zeros(n, dtype=np.float32)
    vector_ok = False
    try:
        t_enc_start = time.time()
        with encode_lock:
            query_emb = model.encode([query], normalize_embeddings=True)
        query_emb = np.array(query_emb, dtype=np.float32)
        t_enc_ms = int((time.time() - t_enc_start) * 1000)

        # encode後にGPUキャッシュ解放
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        t_faiss_start = time.time()
        k = min(top_k * 3, n)
        faiss_scores, faiss_ids = faiss_index.search(query_emb, k)
        faiss_scores = faiss_scores[0]
        faiss_ids = faiss_ids[0]

        for score, idx in zip(faiss_scores, faiss_ids):
            if idx >= 0:
                vec_scores[idx] = max(0, float(score))
        vector_ok = True
        t_faiss_ms = int((time.time() - t_faiss_start) * 1000)

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        log.warning(f"GPU OOM during search, using BM25 only: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hybrid_alpha = 0.0  # BM25のみにフォールバック
        t_enc_ms = -1
        t_faiss_ms = -1

    # BM25検索
    t_bm25_start = time.time()
    query_tokens = _tokenize_japanese(query)
    bm25_raw = bm25_index.get_scores(query_tokens)

    # BM25スコアを0-1に正規化
    bm25_max = max(bm25_raw) if max(bm25_raw) > 0 else 1.0
    bm25_scores = np.array(bm25_raw, dtype=np.float32) / bm25_max
    t_bm25_ms = int((time.time() - t_bm25_start) * 1000)

    # --- RRF（Reciprocal Rank Fusion）---
    # 線形ブレンドの代わりにRRFでランク融合（ランクベースでスケール不変）
    candidate_k = min(top_k * 3, n)

    if vector_ok:
        # ベクトルとBM25それぞれのランクを計算
        vec_rank_order = np.argsort(vec_scores)[::-1]
        bm25_rank_order = np.argsort(bm25_scores)[::-1]

        vec_rank = np.zeros(n, dtype=np.float32)
        bm25_rank = np.zeros(n, dtype=np.float32)
        for rank, idx in enumerate(vec_rank_order):
            vec_rank[idx] = rank + 1  # 1-based
        for rank, idx in enumerate(bm25_rank_order):
            bm25_rank[idx] = rank + 1

        # RRFスコア: 1/(k+rank_vec) + 1/(k+rank_bm25)
        combined = 1.0 / (RRF_K + vec_rank) + 1.0 / (RRF_K + bm25_rank)
    else:
        combined = bm25_scores

    top_indices = np.argsort(combined)[::-1][:candidate_k]

    # メタデータ取得 + Weibull decay + 3層昇格
    t_meta_start = time.time()
    meta_map = _get_chunk_meta([int(i) for i in top_indices])
    t_meta_ms = int((time.time() - t_meta_start) * 1000)

    log.info(f"  [perf] encode={t_enc_ms}ms faiss={t_faiss_ms}ms bm25={t_bm25_ms}ms meta={t_meta_ms}ms (RRF k={RRF_K})")

    results = []
    for idx in top_indices:
        relevance = float(combined[idx])
        chunk_key = str(int(idx))
        meta = meta_map.get(chunk_key, {})

        importance = meta.get("importance") if meta else None
        if importance is None:
            importance = _compute_importance_from_path(chunks[idx]["source"])

        tier = meta.get("tier", "peripheral") if meta else "peripheral"
        recency = _compute_decay(meta.get("last_accessed"), tier) if meta else 0.5

        # 最終スコア = relevance * 0.5 + recency * 0.3 + importance * 0.2
        final_score = (
            RELEVANCE_WEIGHT * relevance +
            RECENCY_WEIGHT * recency +
            IMPORTANCE_WEIGHT * importance
        )

        if final_score < min_score:
            continue

        chunk_scope = chunks[idx].get("scope", "general")

        # スコープフィルタ（指定時のみ）
        if scope and chunk_scope != scope:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "section": chunks[idx]["section"],
            "scope": chunk_scope,
            "score": round(final_score, 4),
            "relevance_score": round(relevance, 4),
            "recency_score": round(recency, 4),
            "importance_score": round(importance, 4),
            "tier": tier,
            "chunk_id": int(idx),
            "vector_ok": vector_ok,
        })

    # decay調整後のスコアで再ソート
    results.sort(key=lambda x: x["score"], reverse=True)

    # リランキング上位を拡大取得（リランク+MMRで絞るため）
    rerank_candidates = results[:RERANKER_TOP_N]

    # Stage 4: クロスエンコーダリランキング
    t_rerank_start = time.time()
    rerank_candidates = _rerank(query, rerank_candidates)
    t_rerank_ms = int((time.time() - t_rerank_start) * 1000)

    # Stage 5: MMR多様性フィルタ
    t_mmr_start = time.time()
    query_emb_for_mmr = query_emb if vector_ok else None
    final_results = _apply_mmr(rerank_candidates, query_emb_for_mmr, top_k)
    t_mmr_ms = int((time.time() - t_mmr_start) * 1000)

    log.info(f"  [pipeline] rerank={t_rerank_ms}ms mmr={t_mmr_ms}ms → {len(final_results)} results")

    # アクセス記録を非同期で更新
    accessed_ids = [r["chunk_id"] for r in final_results]
    threading.Thread(target=_record_access, args=(accessed_ids,), daemon=True).start()

    return final_results


# --- ファイル変更監視 ---
class IndexUpdateHandler(FileSystemEventHandler):
    def __init__(self):
        self._timer = None
        self._lock = threading.Lock()

    def on_any_event(self, event):
        if event.is_directory:
            return
        src = event.src_path
        if not (src.endswith(".md") or src.endswith(".jsonl")):
            return

        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(DEBOUNCE_SECONDS, self._rebuild)
            self._timer.daemon = True
            self._timer.start()

    def _rebuild(self):
        log.info("File change detected, rebuilding index...")
        try:
            build_index()
        except Exception as e:
            log.error(f"Rebuild failed: {e}")


def start_file_watcher():
    """watchdogでファイル変更を監視"""
    handler = IndexUpdateHandler()
    observer = Observer()
    for path in INDEX_PATHS:
        if os.path.exists(path):
            observer.schedule(handler, path, recursive=True)
            log.info(f"Watching: {path}")
    observer.daemon = True
    observer.start()
    return observer


# --- API エンドポイント ---

@app.get("/")
async def root():
    """ルートパスへのヘルスチェックポーリングに対応"""
    return await health()


@app.get("/health")
async def health():
    tier_stats = {"peripheral": 0, "working": 0, "core": 0}
    try:
        conn = _get_meta_db()
        for row in conn.execute("SELECT tier, COUNT(*) as cnt FROM chunk_meta GROUP BY tier"):
            tier_stats[row["tier"]] = row["cnt"]
        conn.close()
    except Exception:
        pass
    return {
        "status": "ok" if server_state["model_loaded"] else "loading",
        "version": "3.0.0",
        "model_loaded": model.is_loaded,
        "model_stats": model.stats(),
        "index_built": server_state["index_built"],
        "device": model.device,
        "reranker_loaded": reranker_model is not None,
        "reranker_enabled": RERANKER_ENABLED,
        "mmr_enabled": MMR_ENABLED,
        "tier_stats": tier_stats,
    }


@app.post("/v1/embeddings")
async def embeddings(request: Request, authorization: Optional[str] = Header(None)):
    verify_auth(authorization)

    if model is None:
        raise HTTPException(status_code=503, detail="Model still loading")

    if server_state.get("indexing_in_progress"):
        raise HTTPException(status_code=503, detail="Index building in progress, embeddings API temporarily unavailable")

    body = await _parse_json_body(request)
    inputs = body.get("input", [])
    if isinstance(inputs, str):
        inputs = [inputs]

    start = time.time()
    # GPU安全エンコード（小バッチ + OOMフォールバック）— スレッドプールで実行
    def _do_encode():
        with encode_lock:
            try:
                return model.encode(inputs, batch_size=EMBEDDING_BATCH_SIZE, normalize_embeddings=True)
            except torch.cuda.OutOfMemoryError:
                log.warning("GPU OOM in /v1/embeddings, falling back to CPU")
                torch.cuda.empty_cache()
                return model.encode(inputs, batch_size=1, normalize_embeddings=True, device="cpu")

    loop = asyncio.get_event_loop()
    embs = await loop.run_in_executor(None, _do_encode)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elapsed = int((time.time() - start) * 1000)
    log.info(f"{len(inputs)} embedding(s) in {elapsed}ms")

    data = []
    for i, emb in enumerate(embs):
        data.append({
            "object": "embedding",
            "embedding": emb.tolist(),
            "index": i,
        })

    return {
        "object": "list",
        "data": data,
        "model": body.get("model", "bge-m3"),
        "usage": {
            "prompt_tokens": sum(len(t) for t in inputs),
            "total_tokens": sum(len(t) for t in inputs),
        },
    }


async def _parse_json_body(request: Request) -> dict:
    """リクエストボディをJSONとしてパース。Windows curlのcp932対策付き。"""
    raw = await request.body()
    for enc in ("utf-8", "cp932", "shift_jis", "latin-1"):
        try:
            text = raw.decode(enc)
            return json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise HTTPException(status_code=400, detail="Cannot decode request body as JSON")


@app.post("/v1/search")
async def search(request: Request, authorization: Optional[str] = Header(None)):
    verify_auth(authorization)

    if not server_state["index_built"]:
        raise HTTPException(status_code=503, detail="Index not built yet")

    body = await _parse_json_body(request)
    query = body.get("query", "")
    top_k = body.get("top_k", DEFAULT_TOP_K)
    min_score = body.get("min_score", DEFAULT_MIN_SCORE)
    hybrid_alpha = body.get("hybrid_alpha", DEFAULT_HYBRID_ALPHA)
    scope = body.get("scope", None)  # スコープフィルタ（optional）

    if not query:
        raise HTTPException(status_code=400, detail="query is required")

    start = time.time()
    # 再構築中なら検索を優先させるシグナル
    _search_pending.set()
    # GPU重い処理をスレッドプールで実行（イベントループをブロックしない）
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None, lambda: hybrid_search(query, top_k, min_score, hybrid_alpha, scope=scope)
    )
    elapsed_ms = int((time.time() - start) * 1000)

    log.info(f"Search '{query[:40]}...' → {len(results)} results in {elapsed_ms}ms (scope={scope})")

    return {
        "results": results,
        "search_time_ms": elapsed_ms,
        "total_indexed": server_state["total_chunks"],
    }


@app.get("/v1/index/status")
async def index_status():
    return {
        "built": server_state["index_built"],
        "total_chunks": server_state["total_chunks"],
        "total_files": server_state["total_files"],
        "build_time_ms": server_state["index_build_time_ms"],
        "last_rebuild": server_state["last_rebuild"],
        "device": server_state["device"],
        "index_paths": INDEX_PATHS,
    }


@app.post("/v1/graph/expand")
async def graph_expand(request: Request, authorization: Optional[str] = Header(None)):
    """Obsidian wikilinkグラフを展開。ソースファイルのリンク先/リンク元を返す。"""
    verify_auth(authorization)

    if obsidian_graph is None or not server_state.get("graph_built"):
        raise HTTPException(status_code=503, detail="Graph not built yet")

    body = await _parse_json_body(request)
    source = body.get("source", "")
    depth = min(body.get("depth", 1), 3)  # 最大3段階

    if not source:
        raise HTTPException(status_code=400, detail="source is required")

    # グラフ展開はI/Oバウンド — スレッドプールで実行
    def _do_expand():
        _linked = obsidian_graph.expand(source, depth=depth)
        _fm = obsidian_graph.get_frontmatter(source)
        return _linked, _fm

    loop = asyncio.get_event_loop()
    linked, frontmatter = await loop.run_in_executor(None, _do_expand)

    return {
        "source": source,
        "linked_files": linked,
        "frontmatter": frontmatter,
        "count": len(linked),
    }


def _find_duplicates(text: str, threshold: float = DEDUP_SIMILARITY_THRESHOLD) -> list[dict]:
    """FAISSインデックスで既存チャンクとの類似度を検索し、重複候補を返す。
    O(1)のFAISS検索なので81,000チャンクでも高速。"""
    if not DEDUP_ENABLED or faiss_index is None or model is None:
        return []

    try:
        with encode_lock:
            query_emb = model.encode([text[:512]], normalize_embeddings=True)
        query_emb = np.array(query_emb, dtype=np.float32)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 上位5件の類似チャンクを取得
        k = min(5, faiss_index.ntotal)
        scores, ids = faiss_index.search(query_emb, k)
        scores = scores[0]
        ids = ids[0]

        duplicates = []
        with index_lock:
            for score, idx in zip(scores, ids):
                if idx >= 0 and float(score) >= threshold:
                    duplicates.append({
                        "chunk_id": int(idx),
                        "similarity": round(float(score), 4),
                        "source": chunks[idx]["source"],
                        "section": chunks[idx]["section"],
                        "text_preview": chunks[idx]["text"][:200],
                    })
        return duplicates
    except Exception as e:
        log.warning(f"Dedup search failed: {e}")
        return []


def _classify_category(text: str) -> str:
    """パターンマッチでテキストのカテゴリを推定（LLM不要）。
    memory-lancedb-proの6カテゴリに対応:
    error, lesson, preference, event, entity, pattern"""
    text_lower = text.lower()
    best_category = "general"
    best_count = 0

    for category, patterns in CATEGORY_PATTERNS:
        match_count = sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))
        if match_count > best_count:
            best_count = match_count
            best_category = category

    return best_category if best_count >= 1 else "general"


@app.post("/v1/record")
async def record_importance(request: Request, authorization: Optional[str] = Header(None)):
    """記憶の記録。重複チェック + カテゴリ自動分類 + importance記録。
    重複が検出された場合、duplicates配列で類似チャンク情報を返す。"""
    verify_auth(authorization)

    body = await _parse_json_body(request)
    source = body.get("source", "")
    importance = body.get("importance", 0.5)
    chunk_text = body.get("text", "")
    skip_dedup = body.get("skip_dedup", False)

    if not source and not chunk_text:
        raise HTTPException(status_code=400, detail="source or text is required")

    importance = max(0.0, min(1.0, float(importance)))

    # 重複チェック（テキスト指定時のみ）
    duplicates = []
    if chunk_text and not skip_dedup:
        duplicates = _find_duplicates(chunk_text)
        if duplicates:
            log.info(f"  [dedup] Found {len(duplicates)} similar chunks (top: {duplicates[0]['similarity']:.3f})")

    # カテゴリ自動分類
    category = _classify_category(chunk_text) if chunk_text else "general"

    try:
        conn = _get_meta_db()
        now = datetime.now(timezone.utc).isoformat()

        # チャンクIDを特定（テキストマッチ or ソースファイル全チャンク）
        matched_ids = []
        if chunk_text:
            prefix = chunk_text[:100]
            with index_lock:
                for i, c in enumerate(chunks):
                    if c["text"].startswith(prefix):
                        matched_ids.append(str(i))
                        break
        elif source:
            with index_lock:
                for i, c in enumerate(chunks):
                    if c["source"] == source:
                        matched_ids.append(str(i))

        for cid in matched_ids:
            conn.execute("""
                INSERT INTO chunk_meta (chunk_id, source, importance, last_accessed)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    importance = ?,
                    source = ?
            """, (cid, source, importance, now, importance, source))

        conn.commit()
        conn.close()

        result = {
            "status": "ok",
            "matched_chunks": len(matched_ids),
            "importance": importance,
            "category": category,
        }

        # 重複が見つかった場合は情報を返す（呼び出し元が判断できるように）
        if duplicates:
            result["duplicates"] = duplicates
            result["is_duplicate"] = duplicates[0]["similarity"] >= DEDUP_SIMILARITY_THRESHOLD

        return result

    except Exception as e:
        log.error(f"Record importance failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/reflection/check")
async def reflection_check(request: Request, authorization: Optional[str] = Header(None)):
    """importance蓄積をチェックし、reflectionトリガーが必要か判定する。"""
    verify_auth(authorization)

    body = await _parse_json_body(request)
    importance = body.get("importance", 0.0)

    with reflection_lock:
        today = datetime.now().strftime("%Y-%m-%d")

        # 日付が変わったらリセット
        if reflection_state["daily_date"] != today:
            reflection_state["daily_date"] = today
            reflection_state["daily_count"] = 0

        # importance蓄積
        reflection_state["accumulated_importance"] += importance

        # トリガー判定
        should_trigger = False
        reason = ""

        if reflection_state["accumulated_importance"] >= reflection_state["threshold"]:
            # 最低間隔チェック
            if reflection_state["last_triggered"]:
                last = datetime.fromisoformat(reflection_state["last_triggered"])
                elapsed_min = (datetime.now() - last).total_seconds() / 60
                if elapsed_min < reflection_state["min_interval_minutes"]:
                    reason = f"interval: {elapsed_min:.0f}min < {reflection_state['min_interval_minutes']}min"
                elif reflection_state["daily_count"] >= reflection_state["max_daily"]:
                    reason = f"daily limit: {reflection_state['daily_count']} >= {reflection_state['max_daily']}"
                else:
                    should_trigger = True
            else:
                if reflection_state["daily_count"] >= reflection_state["max_daily"]:
                    reason = f"daily limit: {reflection_state['daily_count']} >= {reflection_state['max_daily']}"
                else:
                    should_trigger = True

        return {
            "should_trigger": should_trigger,
            "accumulated_importance": round(reflection_state["accumulated_importance"], 2),
            "threshold": reflection_state["threshold"],
            "daily_count": reflection_state["daily_count"],
            "reason": reason if not should_trigger else "threshold_reached",
        }


@app.post("/v1/reflection/reset")
async def reflection_reset(authorization: Optional[str] = Header(None)):
    """reflection実行後にカウンターをリセットする。"""
    verify_auth(authorization)

    with reflection_lock:
        reflection_state["accumulated_importance"] = 0.0
        reflection_state["last_triggered"] = datetime.now().isoformat()
        reflection_state["daily_count"] += 1

    return {
        "status": "reset",
        "daily_count": reflection_state["daily_count"],
    }


@app.post("/v1/index/rebuild")
async def index_rebuild(authorization: Optional[str] = Header(None)):
    verify_auth(authorization)

    thread = threading.Thread(target=build_index, daemon=True)
    thread.start()
    return {"status": "rebuilding", "message": "Index rebuild started in background"}


# --- 起動 ---
def _build_obsidian_graph():
    """Obsidian Vaultのwikilink構造をグラフとして構築"""
    global obsidian_graph
    start = time.time()
    try:
        obsidian_graph = ObsidianGraph()
        obsidian_graph.build(OBSIDIAN_PATHS)
        elapsed = int((time.time() - start) * 1000)
        server_state["graph_built"] = True
        server_state["graph_files"] = len(obsidian_graph.file_index)
        log.info(f"Obsidian graph built in {elapsed}ms ({len(obsidian_graph.file_index)} files)")
    except Exception as e:
        log.error(f"Obsidian graph build failed: {e}")
        obsidian_graph = None


def startup():
    """モデルロード → インデックス構築 → ファイル監視 → メタDB初期化"""
    # メタDB初期化
    _init_meta_db()

    # GPU/CPU判定
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        log.info(f"GPU detected: {gpu_name} ({vram_total:.1f}GB VRAM)")

        # VRAM使用量を制限（画像生成との共存のため）
        torch.cuda.set_per_process_memory_fraction(GPU_VRAM_FRACTION, 0)
        vram_limit = vram_total * GPU_VRAM_FRACTION
        log.info(f"VRAM limit set to {GPU_VRAM_FRACTION*100:.0f}% ({vram_limit:.1f}GB)")
    else:
        device = "cpu"
        log.warning("No GPU detected, using CPU (slower)")

    server_state["device"] = device

    # モデルロード（Dynamic VRAM方式: LazyModelManagerが管理）
    model.device = device
    model.force_load()  # 起動時は即ロード（初回検索の遅延を避ける）
    server_state["model_loaded"] = model.is_loaded

    # インデックスロード（キャッシュ優先 → フォールバックでフルビルド）
    cache_loaded = _load_index_cache()
    if not cache_loaded:
        build_index()
    else:
        # キャッシュロード成功 → バックグラウンドで差分更新（5分後、検索を即座にブロックしない）
        log.info("Cache loaded, scheduling background diff rebuild in 5min...")
        threading.Timer(300.0, build_index).start()

    # Obsidianグラフ構築（軽量、数秒）
    _build_obsidian_graph()

    # ファイル変更監視
    start_file_watcher()



@app.on_event("startup")
async def on_startup():
    thread = threading.Thread(target=startup, daemon=True)
    thread.start()


if __name__ == "__main__":
    log.info(f"Starting embedding search server on port {PORT}...")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
