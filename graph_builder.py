"""
graph_builder.py — Obsidianリンク構造グラフ

A-Mem（NeurIPS 2025）のZettelkasten方式を参考に、
Obsidian Vaultのwikilink構造をグラフとして構築し、
関連ファイルの展開（想起）を可能にする。

使い方:
    graph = ObsidianGraph()
    graph.build(["/path/to/vault1", "/path/to/vault2"])
    linked_files = graph.expand("source_file.md", depth=1)
"""

import os
import re
import logging
from pathlib import Path
from typing import Optional
from collections import defaultdict

log = logging.getLogger("obsidian-graph")

# Wikilink正規表現: [[ファイル名]] or [[ファイル名|表示名]] or [[ファイル名#セクション]]
WIKILINK_RE = re.compile(r'\[\[([^\]|#]+?)(?:#[^\]|]*)?(?:\|[^\]]+?)?\]\]')

# YAMLフロントマター正規表現
FRONTMATTER_RE = re.compile(r'^---\n(.*?)\n---', re.DOTALL)


class ObsidianGraph:
    """Obsidian Vaultのwikilink構造をグラフとして管理"""

    def __init__(self):
        self.forward_links: dict[str, set[str]] = defaultdict(set)  # source → {targets}
        self.back_links: dict[str, set[str]] = defaultdict(set)     # target → {sources}
        self.file_index: dict[str, str] = {}                         # filename (no ext) → full path
        self.frontmatter: dict[str, dict] = {}                       # full path → parsed frontmatter
        self._built = False

    def build(self, paths: list[str]) -> None:
        """指定パスの全.mdファイルからwikilink構造を構築"""
        self.forward_links.clear()
        self.back_links.clear()
        self.file_index.clear()
        self.frontmatter.clear()

        # Step 1: ファイルインデックス構築
        for base_path in paths:
            base = Path(base_path)
            if not base.exists():
                continue
            for md_file in base.rglob("*.md"):
                name = md_file.stem  # 拡張子なし
                fpath = str(md_file)
                self.file_index[name.lower()] = fpath

        # Step 2: wikilink解析
        file_count = 0
        link_count = 0

        for base_path in paths:
            base = Path(base_path)
            if not base.exists():
                continue
            for md_file in base.rglob("*.md"):
                try:
                    text = md_file.read_text(encoding="utf-8", errors="replace")
                    fpath = str(md_file)

                    # フロントマター抽出
                    fm_match = FRONTMATTER_RE.match(text)
                    if fm_match:
                        self.frontmatter[fpath] = self._parse_frontmatter(fm_match.group(1))

                    # wikilink抽出
                    for match in WIKILINK_RE.finditer(text):
                        target_name = match.group(1).strip()
                        target_path = self.file_index.get(target_name.lower())
                        if target_path and target_path != fpath:
                            self.forward_links[fpath].add(target_path)
                            self.back_links[target_path].add(fpath)
                            link_count += 1

                    file_count += 1
                except Exception as e:
                    log.warning(f"Error parsing {md_file}: {e}")

        self._built = True
        log.info(f"Obsidian graph built: {file_count} files, {link_count} links, "
                 f"{len(self.file_index)} indexed names")

    def expand(self, source: str, depth: int = 1) -> list[dict]:
        """ソースファイルのリンク先/リンク元を展開

        Args:
            source: ファイルパスまたはファイル名（拡張子なし）
            depth: 展開の深さ（1=直接リンクのみ）

        Returns:
            [{"path": str, "direction": "forward"|"backward", "depth": int}, ...]
        """
        if not self._built:
            return []

        # ソースファイルのパスを解決
        source_path = self._resolve_path(source)
        if not source_path:
            return []

        visited = {source_path}
        result = []
        current_level = {source_path}

        for d in range(1, depth + 1):
            next_level = set()
            for node in current_level:
                # Forward links
                for target in self.forward_links.get(node, set()):
                    if target not in visited:
                        visited.add(target)
                        next_level.add(target)
                        result.append({
                            "path": target,
                            "direction": "forward",
                            "depth": d,
                        })

                # Backward links
                for source_node in self.back_links.get(node, set()):
                    if source_node not in visited:
                        visited.add(source_node)
                        next_level.add(source_node)
                        result.append({
                            "path": source_node,
                            "direction": "backward",
                            "depth": d,
                        })

            current_level = next_level
            if not current_level:
                break

        return result

    def get_frontmatter(self, source: str) -> dict:
        """ファイルのフロントマターを取得"""
        source_path = self._resolve_path(source)
        if not source_path:
            return {}
        return self.frontmatter.get(source_path, {})

    def _resolve_path(self, source: str) -> Optional[str]:
        """ファイル名またはパスからフルパスを解決"""
        # フルパスとして存在するか
        if source in self.forward_links or source in self.back_links or source in self.frontmatter:
            return source

        # ファイル名（拡張子なし）で検索
        name = Path(source).stem.lower()
        return self.file_index.get(name)

    @staticmethod
    def _parse_frontmatter(text: str) -> dict:
        """YAMLフロントマターを簡易パース"""
        result = {}
        current_key = None
        current_list = None

        for line in text.split("\n"):
            line = line.rstrip()
            if not line:
                continue

            # リストアイテム
            if line.startswith("  - ") or line.startswith("- "):
                if current_key and current_list is not None:
                    current_list.append(line.lstrip(" -").strip())
                continue

            # キー:値
            if ":" in line:
                if current_key and current_list is not None:
                    result[current_key] = current_list

                key, _, val = line.partition(":")
                key = key.strip()
                val = val.strip()

                if val:
                    # インラインリスト [a, b, c]
                    if val.startswith("[") and val.endswith("]"):
                        result[key] = [v.strip().strip('"\'') for v in val[1:-1].split(",")]
                    else:
                        result[key] = val.strip('"\'')
                    current_key = None
                    current_list = None
                else:
                    # 次の行がリスト
                    current_key = key
                    current_list = []

        if current_key and current_list is not None:
            result[current_key] = current_list

        return result
