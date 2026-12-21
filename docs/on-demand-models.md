# オンデマンドのローカルモデル

## このMacから使う

```sh
local-model start
local-model status
curl -fsS http://127.0.0.1:44600/health
curl -fsS http://127.0.0.1:44600/v1/models
```

[APIの操作画面](http://127.0.0.1:44600/docs) でエンドポイントを開き、**Try it out** から入力例を選んで **Execute** すると、このMac上で推論できます。ファイル入力では音声または画像を選択してください。`/openapi.json` から同じ入力例を取得できます。

OpenAI互換クライアントには `base_url="http://127.0.0.1:44600/v1"` を指定します。既定では認証は無効です。クライアントでキーが必須の場合は `api_key="local"` が使えます。ローカルのモデルだけにリクエストを渡し、クラウドへの転送は行いません。

```sh
curl -fsS http://127.0.0.1:44600/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-vl-4b-instruct-4bit","messages":[{"role":"user","content":"日本の首都は？"}],"max_tokens":64}'
```

| 用途 | モデルID | エンドポイント |
| --- | --- | --- |
| チャット・画像認識 | `qwen3-vl-4b-instruct-4bit` | `POST /v1/chat/completions`、`POST /v1/responses` |
| 日本語の文字起こし・時刻取得 | `qwen3-asr-1.7b` | `POST /v1/audio/transcriptions` |
| 音声合成 | `miyabi-tts` | `POST /v1/audio/speech` |
| 日本語の埋め込み | `ruri-v3-310m`（768次元） | `POST /v1/embeddings` |
| OCR | `pp-ocrv6-medium` | `POST /v1/ocr` |

- `/v1/models` は起動時に重みと実行ファイルが見つかったモデルを返します。`endpoints` で各モデルの対応APIを確認できます。`/health` の `loaded` は現在メモリに読み込まれているモデルです。
- Qwen3-VLはストリーミングに対応します。Responsesは会話を保存しないため、各回の `input` に必要な履歴も含めます。短い応答には `/v1/chat/completions` が便利です。
- Miyabiの声は `GET /v1/audio/voices` から取得できます。
- 埋め込みは1回128件まで、各入力は先頭512トークンまで使います。検索用途のRuriでは「検索クエリ: 」「検索文書: 」を入力の先頭に付けます。検索時には登録時と同じモデルを指定します。
- OCRはPNG、JPEG、WebPの画像（20 MiB、2,500万画素まで）から全文と行ごとの文字、信頼度、座標 `[左, 上, 右, 下]` を返します。

```sh
base=http://127.0.0.1:44600/v1
curl -fsS "$base/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"ruri-v3-310m","input":["検索クエリ: 京都の観光地","検索文書: 京都には清水寺があります。"]}'
curl -fsS "$base/ocr" -F 'model=pp-ocrv6-medium' -F 'file=@screen.png'
curl -fsS "$base/responses" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-vl-4b-instruct-4bit","input":"俳句を一句作ってください。","max_output_tokens":128}'
```

## このMacでの文字認識の比較

日本語の通常の印刷文字、英数字混じりの文章、小さな文字を各4枚ずつ画像にして、同じ12枚を各モデルに入力しました。NFKC正規化後に空白と改行を除き、正解420文字に対する挿入・削除・置換の最小回数を集計しました。処理時間はモデルごとに最初の1枚を除いた11枚の中央値です。

| モデル | 文字誤り率 | 1枚あたりの処理時間 |
| --- | ---: | ---: |
| PP-OCRv6 medium | 2 / 420（0.48%） | 0.42秒 |
| Qwen3-VL 4B 4bit | 2 / 420（0.48%） | 1.73秒 |
| PP-OCRv5 server（比較後に削除） | 13 / 420（3.10%） | 0.39秒 |

この条件で文字を読み取るなら、位置情報も取れるPP-OCRv6 mediumが便利です。手書き、実際のスキャン画像、複雑な表は比較していません。

## 起動と停止

`local-model start` はログイン中だけ有効なlaunchdジョブ `com.local-llm.model-api` を起動します。ターミナルを閉じても使えます。停止は `local-model stop`、再ログイン後は `local-model start` です。既存のLaunchAgentや汎用LLM用の `.env` は変更しません。ログは `~/Library/Application Support/local-llm/runtime/on-demand/api.log` にあります。

モデルは最初のリクエスト時に読み込み、使用終了から約120秒で解放します。Qwen3-VLとASRは同時に1種類だけ読み込み、推論が終わってから切り替えます。起動直後や切り替え時は待ち時間があるため、クライアントのタイムアウトには余裕を持たせてください。

フォアグラウンドで起動する場合は `local-model api --port 44600 --idle-seconds 120` を実行します。同じポートのバックグラウンドAPIは先に停止してください。全モデルの共通入口は `127.0.0.1` のみで待ち受けます。Pythonの内部通信には非公開ディレクトリのUnixソケットを使います。

## 単発実行と3モデルの事前読み込み

Apple Silicon MacでLARM学習済みのASR・TTSとQwen3-VLを利用できます。モデルは `~/Library/Application Support/local-llm/models` にあります。

| 用途 | モデルID | API |
| --- | --- | --- |
| ASR | `qwen3-asr-1.7b` | `POST /v1/audio/transcriptions` |
| TTS | `miyabi-tts` | `POST /v1/audio/speech` |
| VLM | `qwen3-vl-4b-instruct-4bit` | `POST /v1/chat/completions` |

### CLIで1回だけ実行

```sh
local-model asr input.wav
local-model asr input.wav --format verbose_json
local-model tts '接続を確認しました。' --voice lady -o output.wav
local-model vlm '画面に表示されている項目を説明してください。' --image screen.png
```

ASRは既定で日本語です。`verbose_json` には区間と語の時刻が入ります。TTSの声は `lady`、`dandy`、`maid` から選べます。VLMには `--image` を繰り返してPNG、JPEG、WebPを渡せます。CLIは各コマンドの終了時にモデルを解放します。

### ASR・Miyabi・Qwen3-VLだけを事前に読み込む場合

以下の起動方法は `start` や `api` と同じポートを使います。共通APIが起動中なら、この起動手順を省略して以下のリクエスト例を使えます。

```sh
local-model serve
```

上記の3モデルを読み込み、`http://127.0.0.1:44600/v1` で待ち受けます。ASRとVLMだけ使う場合は `local-model serve --only asr vlm` を実行します。ポートは `--port` で指定できます。起動したターミナルの `Ctrl+C` で終了します。

別のターミナルで、ヘルスチェックとモデル一覧を確認できます。

```sh
curl -fsS http://127.0.0.1:44600/health
curl -fsS http://127.0.0.1:44600/v1/models
```

```sh
curl -fsS http://127.0.0.1:44600/v1/audio/transcriptions \
  -F 'model=qwen3-asr-1.7b' -F 'language=ja' -F 'file=@input.wav' \
  -F 'response_format=verbose_json' \
  -F 'timestamp_granularities[]=segment' -F 'timestamp_granularities[]=word'

curl -fsS http://127.0.0.1:44600/v1/audio/speech \
  -H 'Content-Type: application/json' \
  --data '{"model":"miyabi-tts","input":"接続を確認しました。","voice":"lady","response_format":"wav"}' \
  -o output.wav

python3 - <<'PY' | curl -fsS http://127.0.0.1:44600/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path

image = base64.b64encode(Path('screen.png').read_bytes()).decode('ascii')
print(json.dumps({
    'model': 'qwen3-vl-4b-instruct-4bit',
    'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': '画面を説明してください。'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + image}},
    ]}],
}))
PY
```

認証を有効にする場合は、起動時に `LOCAL_LLM_REQUIRE_AUTH=true` と `LOCAL_LLM_ACCESS_TOKEN` を環境変数で渡し、クライアントは `Authorization: Bearer …` を付けます。

## 再配備と検証

埋め込みには、このリポジトリの `.venv-decisions` のPyTorchとTransformersを使用します。Ruriはモデル保存先の `embedding/` またはHugging Faceのローカルキャッシュ、OCRは `~/.paddlex/official_models` を参照します。OCRの環境を作り直す場合だけ、以下を実行してください。

```sh
runtime="$HOME/Library/Application Support/local-llm/runtime/on-demand"
python3.12 -m venv "$runtime/ocr-venv"
"$runtime/ocr-venv/bin/python" -m pip install -r local_models/requirements-ocr.txt
```

起動中のAPIを全モデルで確認する場合は、リポジトリ直下で次を実行します。テスト用画像と合成音声を使い、モデルを順に読み込みます。

```sh
"$HOME/Library/Application Support/local-llm/runtime/on-demand/venv/bin/python" scripts/smoke_local_models.py
```

モデル保存先にLARMのパッケージとQwen3-VLを置いた状態で `./scripts/install_local_models.sh` を実行します。コマンドは `~/.local/bin/local-model` に入ります。ASRは同梱のT3、SFの順に差分をFP32で適用します。語の時刻には `Qwen3-ForcedAligner-0.6B` を使います。既存のスナップショットを別の場所から利用する場合は `LOCAL_LLM_ALIGNER_SOURCE` に指定します。TTSはApple Silicon向けの [speech.cpp 0.20.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.20.0) で同梱のGGUFを読み込みます。
