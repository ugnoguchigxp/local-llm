# Laya / Needle v3 Warm API

日本語の指示から棒人間の動作を選ぶ用途には、まず `laya-multilingual` を使う。
`needle-v3` も常駐させ、英語のツール選択・引数抽出を比較できるようにした。
モデルは起動時に読み込み、ウォームアップした後で受付を開始する。

## このMacの設定

2026-10-01、MacBook Air M4 / メモリ32GB / GPU10コアで確認。

| Provider / model ID | 本体容量 | 実行環境 | 用途 |
|---|---:|---|---|
| `laya-multilingual` | 643,835,514 bytes | PyTorch MPS（Apple GPU） | 選択肢の判断、評価、真偽判定 |
| `needle-v3` | 35,335,380 bytes | Cactus engine 3.0.2 / CPU | ツール選択、引数抽出 |

- 既存gateway: `http://127.0.0.1:44449`（このMacの `.env` 設定）。
- Laya Warm API: `http://127.0.0.1:44530`。プロセス名は `laya`。
- Needle Warm API: `http://127.0.0.1:44531`。プロセス名は `needle`。
- LaunchAgent: `com.localLlm.laya` / `com.localLlm.needle`。
- 専用Python環境: `.venv-decisions`（Python 3.12）。
- モデル: `models/decisions/laya/multilingual/` と `models/decisions/needle3/`。
- 取得revision: `models/manifests/decisions.json`。ローカルの容量・SHA256は `models/decisions/downloaded.json`。
- 稼働後のRSSはLayaが約1.1GiB、Needleが約115MiB。初期ロードの一時的な使用量、GPU割り当て、入力長によって変わる。

アクティビティモニターで `laya` / `needle` を検索すると、それぞれのモデルを保持する実プロセスが表示される。
専用の小さなmacOS実行ファイル内にPythonを組み込み、別のPython子プロセスを起動せずに推論する。
macOSの `proc_name` で両プロセスの名前を確認済み。

`LOCAL_INFERENCE_ENABLED=false` は既存の汎用LLMの停止設定として維持し、decision providerは
`LOCAL_LLM_DECISIONS_ENABLED=true` で独立して有効化する。汎用LLMの既定モデルは変更しない。

## 起動・停止

初回セットアップ（`uv` とXcode Command Line Toolsの `clang` が必要）:

```bash
./scripts/setup_decision_api.sh
```

専用環境の依存パッケージ、固定revisionのモデル、Apple Silicon用エンジンを取得する。
`laya` / `needle` 実行ファイルを作成し、`.env` をバックアップしてproviderを有効化し、2つのLaunchAgentを登録する。
既存gatewayが起動中ならprovider設定を反映するため再起動する。

```bash
./scripts/launchd_autostart status decisions
./scripts/launchd_autostart disable decisions
./scripts/launchd_autostart enable decisions
./scripts/launchd_autostart status laya
./scripts/launchd_autostart status needle
```

`pnpm start` / `pnpm stop` / `pnpm status` の `all` にも追加済み。
ログは `.debug/launchd-laya.log` / `.debug/launchd-needle.log`。モデル・仮想環境・実行ファイル・ログはGit管理から除外。
Warm APIの起動時と推論時はモデル取得を行わない。SDKのテレメトリも無効化している。

## API

gatewayは両モデルの窓口をまとめる。モデルごとのWarm APIに直接接続する場合は、
Layaが44530、Needleが44531で、それぞれ自分のモデルだけを受付する。
共有の `LOCAL_LLM_REQUIRE_AUTH` / `LOCAL_LLM_ACCESS_TOKEN` 設定に従う。
認証が有効な場合は `Authorization: Bearer ...` を付ける。

| API | 内容 |
|---|---|
| `GET /v1/models` | `laya-multilingual` / `needle-v3` を列挙 |
| `GET /v1/decisions/status` | gatewayから常駐モデルの実際のready状態・読み込み先・処理件数を取得 |
| `GET /health` | 各Warm APIに直接接続する場合のready状態・PID・プロセス名 |
| `POST /v1/systemone` | Layaのtyped decision |
| `POST /v1/needle/completions` | Needleの操作抽出。呼び出しの実行はクライアント側 |
| `POST /v1/chat/completions` | 非ストリーミングのチャット互換入口 |

チャット互換入口では `stream=false` が必要。Layaは追加フィールド `questions` を必須とし、
JSON化した判断結果を `message.content` に返す。Needleは `tools` を必須とし、
`message.tool_calls` を返す。どちらも最後のメッセージはテキストの `user` にする。
`/v1/responses`、自由な会話生成、画像入力、ツール結果からの自律ループには対応しない。

### 日本語の動作選択：Laya

```bash
curl http://127.0.0.1:44449/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "laya-multilingual",
    "state": "右に移動して",
    "questions": {
      "action": {
        "type": "choice",
        "instructions": "指示に合った棒人間の動作を選んでください。",
        "criteria": {
          "left": "左に移動する",
          "right": "右に移動する",
          "jump": "ジャンプする",
          "stop": "停止する"
        }
      }
    }
  }'
```

`answers.action.choice` を操作に使う。`probabilities` と `answer_confidence` も返す。
確信度は実際の指示で評価してから閾値を決める。高い値だけで正しい操作とは限らない。
`max_len` は既定1024、最大8192。状態・質問・選択肢も入力枠を共有する。
`usage.truncated` / `state_tokens_dropped` で切り詰めを確認する。

### 操作と引数の抽出：Needle

```bash
curl http://127.0.0.1:44449/v1/needle/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"needle-v3","input":"Move right"}'
```

`tools` 省略時は `decisions/stickman-tools.json` の `move(direction)` / `jump()` / `stop()` を使う。
独自のJSON Schemaツール、またはOpenAI形式のツールを `tools` に指定できる。
`function_calls` が空なら操作を行わず、`suppressed_calls` に保留された候補があっても
そのまま実行しない。抽出するだけでAPIは棒人間や外部ツールを操作しない。

入力ごとに会話をリセットし、履歴が他の指示へ混ざることを防ぐ。
同じツール定義ではagentも再利用する。ツール定義の変更時はagentを作り直すが、
基盤のNeedleモデルはプロセス内で保持する。それぞれのプロセス内で推論を直列化し、
MPSやNeedleの共有状態へ同時にアクセスしない。LayaとNeedleは独立したプロセスとして並行に動ける。

## 実測とシミュレーターでの使い方

自動起動したサービスにgateway経由で接続したスモーク結果:

| 確認 | 正解数 | 推論時間の中央値 |
|---|---:|---:|
| Laya / 日本語 | 4 / 4 | 54.93ms |
| Needle / 英語 | 4 / 4 | 44.47ms |
| Needle / 日本語 | 1 / 4 | 59.08ms |

確認対象は「左へ・右へ・ジャンプ・停止」の4件だけで、汎用的な正解率ではない。
Needleは日本語の移動・停止を `jump` と誤判定した。日本語の入口にはLayaを推奨し、
Needleは英語入力で比較する。専用の学習はまだ行っていない。
チャット互換入口でもLayaのJSON判断とNeedleの `move(direction=right)` を確認した。
プロセス分離後のテスト208件、追加ファイルのlint、LaunchAgent設定の検証も通過した。

物理演算と描画は通常のゲームループで動かし、モデルは高水準の操作だけ選択する。
モデルの応答を毎フレーム待つと60fpsを維持できない。
必要なら数Hzで選択し、移動は次の選択まで維持、ジャンプは一度だけ発火させる。
今回取得したモデルに特定の2D環境で学習済みの操作能力があるわけではないため、
障害物回避などの判断には位置や状況を状態として渡し、別途評価する。

再検証:

```bash
.venv-decisions/bin/python scripts/smoke_decision_api.py --base-url http://127.0.0.1:44449
LOCAL_INFERENCE_ENABLED=true LOCAL_LLM_DECISIONS_ENABLED=false .venv/bin/python -m pytest -q tests
```

スモーク結果は `.debug/decisions-smoke.json`。Laya日本語・Needle英語の4操作と
チャット互換入口が失敗した場合は終了コードが非ゼロになる。
Needle日本語の誤判定は比較結果として記録し、動作確認の合格条件には含めない。
テスト用の環境変数はそのコマンドだけに適用され、稼働中の設定は変わらない。

providerだけを無効化する場合は `.env` の `LOCAL_LLM_DECISIONS_ENABLED=false` を設定してgatewayを
再起動する。常駐プロセスも止める場合は `disable decisions` を実行する。

一次資料: [Laya](https://github.com/NandhaKishorM/laya)、
[Laya配布元](https://huggingface.co/convaiinnovations/laya)、
[Needle](https://github.com/cactus-compute/needle)、
[Needle配布元](https://huggingface.co/Cactus-Compute/needle3)、
[Needle対応機種](https://www.cactuscompute.com/blog/needle-supported-devices)。
