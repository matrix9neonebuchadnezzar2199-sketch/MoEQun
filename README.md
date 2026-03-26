<div align="center">


╔╦╗╔═╗╔═╗╔═╗ ╦ ╦╔╗╔ ║║║║ ║║╣ ║═╬╗║ ║║║║ ╩ ╩╚═╝╚═╝╚═╝╚╚═╝╝╚╝

**萌えキュン — MoE Smart Expert Placement**

*"Your experts go where they belong — kyun!"*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

</div>

---

## What is MoeQun?

MoeQun は、MoE（Mixture of Experts）モデルを **llama.cpp** で動かすときに、エキスパートの配置を自動最適化するコマンドラインツールです。

**インストール不要。Python標準ライブラリのみ。スクリプト1枚。**

### やること

1. GGUF ファイルのバイナリヘッダを直接読み、モデル構造（レイヤー数、エキスパート数、各テンソルのサイズ）を解析
2. GPU の VRAM 空き容量、システム RAM を自動検出（NVIDIA / AMD 両対応）
3. **常時アクティブな部分**（Attention + Dense FFN + Shared Expert）→ **VRAM**（高速）
4. **ルーティングエキスパート**（大部分の重み、しかし各推論で一部しか使わない）→ VRAM に入る分だけ GPU、残りは **CPU/RAM**（大容量）
5. llama.cpp の `-ot`（override-tensor）引数を自動生成し、そのまま起動

### やらないこと

- カーネルモジュールのインストール
- ドライバの変更
- root 権限を要する操作
- pip / conda でのパッケージ導入
- llama.cpp 本体の改変

## Why MoE + offload?

DeepSeek V3 (671B/A37B) を例にとると：

| 部分 | サイズ | 各トークンで使うか |
|------|--------|-------------------|
| Attention + Dense + Shared Expert | ~18 GB (Q4) | **毎回必ず** |
| Routed Expert (256個) | ~340 GB (Q4) | **8個だけ** (3.1%) |

Dense モデルを丸ごとシステム RAM に置くと PCIe 帯域がボトルネックで壊滅的に遅くなりますが、MoE では各トークンで選ばれるエキスパートの重みだけ転送すれば良いため、転送量が桁違いに小さくなります。

**常に使う部分は速い場所に、たまにしか使わない部分は大きい場所に。**

これが MoeQun の基本戦略です。

## Quick Start

```bash
git clone https://github.com/matrix9neonebuchadnezzar2199-sketch/MoEQun.git
cd MoEQun

# 最適配置レポートを見る
python moeq.py plan -m /path/to/DeepSeek-V3-Q4_K_M.gguf

# そのまま llama-server を起動
python moeq.py serve -m /path/to/DeepSeek-V3-Q4_K_M.gguf

# コンテキスト 32K、RAM 上限 64GB で起動
python moeq.py serve -m /path/to/model.gguf -c 32768 --ram-limit 64

# llama.cpp 引数だけ出力（他ツールとの連携用）
python moeq.py args -m /path/to/model.gguf
Requirements
Python 3.10+（標準ライブラリのみ、pip install 不要）
llama.cpp ビルド済みバイナリ（llama-server / llama-cli が PATH にあること）
GPU ドライバ（NVIDIA: nvidia-smi / AMD: rocm-smi が使えること）
Commands
コマンド	説明
moeq plan -m <gguf>	最適配置レポートを表示（起動しない）
moeq serve -m <gguf>	llama-server を最適設定で起動
moeq cli -m <gguf>	llama-cli を対話モードで起動
moeq args -m <gguf>	llama.cpp 引数のみ標準出力に表示
Options
オプション	説明	デフォルト
-m, --model	GGUF ファイルパス	(必須)
-c, --context-size	コンテキストサイズ	8192
-t, --threads	CPU スレッド数	自動検出
--ram-limit	CPU RAM 使用上限 (GB)	制限なし
--llama-path	llama.cpp バイナリのディレクトリ	PATH から検索
--host	サーバーホスト (serve時)	127.0.0.1
--port	サーバーポート (serve時)	8080
Output Example
  ╔══════════════════════════════════════════════════╗
  ║    ╔╦╗╔═╗╔═╗╔═╗ ╦ ╦╔╗╔                         ║
  ║    ║║║║ ║║╣ ║═╬╗║ ║║║║   v0.1.0                 ║
  ║    ╩ ╩╚═╝╚═╝╚═╝╚╚═╝╝╚╝                         ║
  ║    萌えキュン - MoE Smart Expert Placement        ║
  ╚══════════════════════════════════════════════════╝

  📦 モデル
     ファイル       : DeepSeek-V3-0324-Q4_K_M.gguf
     アーキテクチャ : deepseek2
     MoE            : 256 experts (Active: 8)
     スパース率     : 96.9%
     常時アクティブ : 18.42 GB  ← VRAM優先
     ルーティングExp: 342.58 GB ← CPU配置候補

  🎯 配置戦略
     ┌─ VRAM (高速) ─────────────────────────┐
     │  Attention + Dense FFN + Shared Expert │
     │  + Routed Expert: 3/61 レイヤー        │
     └───────────────────────────────────────┘
            │ PCIe (選ばれた Expert のみ転送)
     ┌─ RAM (大容量) ────────────────────────┐
     │  Routed Expert: 58/61 レイヤー         │
     └───────────────────────────────────────┘

  💡 Tips
     エキスパートの 95% が CPU 配置。スパース率 96.9% のため、
     各トークンで実際に CPU から読む量は限定的です。

  🚀 生成コマンド
     llama-server -m DeepSeek-V3-0324-Q4_K_M.gguf \
       -ngl 62 -c 8192 -fa on -b 4096 -ub 4096 \
       --no-mmap -ot "blk\.(0|1|2)\.=CUDA0,exps=CPU"
Tested Models
モデル	Expert構成	動作確認
DeepSeek-V3-0324	256 exp / 8 active	対象
DeepSeek-R1	256 exp / 8 active	対象
Qwen3-MoE-235B-A22B	128 exp / 8 active	対象
GLM-4.7-Flash	MoE	対象
Kimi K2	MoE	対象
(Dense モデル全般)	-	通常レイヤーオフロード
How It Works (技術詳細)
MoeQun は以下の手順で動作します：

GGUF パース: ファイル先頭のマジックナンバー (GGUF) を確認後、メタデータの key-value ペアを読み取り、expert_count, expert_used_count, block_count 等を抽出。続いてテンソルヘッダを走査し、各テンソルの名前・次元・量子化タイプ・サイズを取得。

テンソル分類: テンソル名の正規表現マッチで ffn_(up|gate|down)_exps 等のパターンに該当するものを「ルーティングエキスパート」、それ以外を「常時アクティブ」に分類。

VRAM 予算計算: 検出された GPU の空き VRAM から、KV キャッシュ推定値と計算バッファを差し引いた残りを「モデル重み用 VRAM 予算」とする。

貪欲配置: 常時アクティブ部分を VRAM に配置した残りで、レイヤー番号順にエキスパートを VRAM に詰めていく。入りきらないレイヤーのエキスパートは CPU 配置。

コマンド生成: 配置結果から llama.cpp の -ngl, -ot 引数を生成。

Roadmap
 v0.1 — 静的最適配置 + llama.cpp ラッパー
 v0.2 — 推論中のエキスパート使用統計収集
 v0.3 — ホット/コールドエキスパートの動的再配置
 v0.4 — エキスパートプリフェッチ（先読み）
 v0.5 — ik_llama.cpp の -sm graph 自動設定対応
Name
MoeQun = MoE (Mixture of Experts) + 萌えキュン

エキスパートが最適な場所に収まってキュンとする。

License
MIT License

Acknowledgments
llama.cpp — 全ての推論処理を担う本体
Doctor-Shotgun's MoE Offload Guide — 配置戦略の知見
GreenBoost — VRAM 拡張の発想の源流
ik_llama.cpp — CPU/GPU ハイブリッド最適化

---

**`H:\TOOL\MoEQun\LICENSE`**

MIT License

Copyright (c) 2026 matrix9neonebuchadnezzar2199-sketch

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


---

**`H:\TOOL\MoEQun\.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
dist/
build/

# OS
.DS_Store
Thumbs.db
Desktop.ini

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# Models (don't commit GGUFs)
*.gguf
*.bin

# Logs
*.log