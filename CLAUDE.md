# Embodied Claude - プロジェクト指示

このプロジェクトは、Claude に身体（目・首・耳・声・脳）を与え、その上に sociality
（社会的中間層）を積む MCP サーバー群です。

## ディレクトリ構造

```
embodied-claude/
├── usb-webcam-mcp/        # USB ウェブカメラ制御（Python）
│   └── src/usb_webcam_mcp/
│       └── server.py      # MCP サーバー実装
│
├── wifi-cam-mcp/          # Wi-Fi PTZ カメラ制御（Python）
│   └── src/wifi_cam_mcp/
│       ├── server.py      # MCP サーバー実装
│       ├── camera.py      # Tapo カメラ制御
│       └── config.py      # 設定管理
│
├── tts-mcp/               # TTS 統合サーバー（ElevenLabs + VOICEVOX）
│   └── src/tts_mcp/
│       ├── server.py      # MCP サーバー実装
│       ├── config.py      # 設定管理
│       ├── playback.py    # 再生ロジック
│       ├── go2rtc.py      # go2rtc プロセス管理
│       └── engines/
│           ├── __init__.py    # TTSEngine Protocol
│           ├── elevenlabs.py  # ElevenLabs エンジン
│           └── voicevox.py    # VOICEVOX エンジン
│
├── memory-mcp/            # 長期記憶システム（Python）
│   └── src/memory_mcp/
│       ├── server.py      # MCP サーバー実装
│       ├── memory.py      # 記憶ストア操作（SQLite + numpy）
│       ├── types.py       # 型定義（Emotion, Category）
│       └── config.py      # 設定管理
│
├── system-temperature-mcp/ # 体温感覚（Python）
│   └── src/system_temperature_mcp/
│       └── server.py      # 温度センサー読み取り
│
├── social-core/           # sociality 共通DB・モデル（Python）
│   └── src/social_core/
│       ├── db.py          # SQLite + migration
│       ├── events.py      # append-only event store
│       └── models.py      # 共通 schema
│
├── sociality-mcp/         # sociality 統合 façade（公開 MCP）
├── social-state-mcp/      # 現在の社会的状態推定（Python）
├── relationship-mcp/      # 関係性の圧縮表現と約束管理（Python）
├── joint-attention-mcp/   # 共同注意と参照解決（Python）
├── boundary-mcp/          # 同意・静寂・プライバシーの行動ゲート（Python）
├── self-narrative-mcp/    # daybook と narrative arc（Python）
│
├── socialPolicy.toml      # boundary-mcp の既定ポリシー
│
└── .claude/               # Claude Code ローカル設定
    └── settings.local.json
```

## 開発ガイドライン

### Python プロジェクト共通

- **パッケージマネージャー**: uv
- **Python バージョン**: 3.13（root `.python-version` で固定）
- **workspace**: 全 Python package が root `.venv` と `uv.lock` を共有
- **テストフレームワーク**: pytest + pytest-asyncio
- **リンター**: ruff
- **非同期**: asyncio ベース

```bash
# 全 package と dev dependency を一括 install
uv sync

# リント
uv run ruff check .

# package ごとのテスト実行
uv run pytest <package-dir>/tests

# サーバー起動
uv run --package <package-name> <server-name>
```

### コミット前のチェック（必須）

root workspace から対象 package を指定して実行すること:

```bash
uv lock --check
uv run ruff check <project-dir>
uv run pytest <project-dir>/tests -v
```

## MCP ツール一覧

### usb-webcam-mcp（目）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `list_cameras` | なし | 接続カメラ一覧 |
| `see` | camera_index?, width?, height? | 画像キャプチャ |

### wifi-cam-mcp（目・首・耳）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `see` | なし | 画像キャプチャ |
| `look_left` | degrees (1-90, default: 30) | 左パン |
| `look_right` | degrees (1-90, default: 30) | 右パン |
| `look_up` | degrees (1-90, default: 20) | 上チルト |
| `look_down` | degrees (1-90, default: 20) | 下チルト |
| `look_around` | なし | 4方向スキャン |
| `camera_info` | なし | デバイス情報 |
| `camera_presets` | なし | プリセット一覧 |
| `camera_go_to_preset` | preset_id | プリセット移動 |
| `listen` | duration (1-30秒), transcribe? | 音声録音 |

#### wifi-cam-mcp（ステレオ視覚/右目がある場合）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `see_right` | なし | 右目で撮影 |
| `see_both` | なし | 左右同時撮影 |
| `right_eye_look_left` | degrees (1-90, default: 30) | 右目を左へ |
| `right_eye_look_right` | degrees (1-90, default: 30) | 右目を右へ |
| `right_eye_look_up` | degrees (1-90, default: 20) | 右目を上へ |
| `right_eye_look_down` | degrees (1-90, default: 20) | 右目を下へ |
| `both_eyes_look_left` | degrees (1-90, default: 30) | 両目を左へ |
| `both_eyes_look_right` | degrees (1-90, default: 30) | 両目を右へ |
| `both_eyes_look_up` | degrees (1-90, default: 20) | 両目を上へ |
| `both_eyes_look_down` | degrees (1-90, default: 20) | 両目を下へ |
| `get_eye_positions` | なし | 両目の角度を取得 |
| `align_eyes` | なし | 右目を左目に合わせる |
| `reset_eye_positions` | なし | 角度追跡をリセット |

### memory-mcp（脳）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `remember` | content, emotion?, importance?, category? | 記憶保存 |
| `search_memories` | query, n_results?, filters... | 検索 |
| `recall` | context, n_results? | 文脈想起 |
| `recall_divergent` | context, n_results?, max_branches?, max_depth?, temperature?, include_diagnostics? | 発散的想起 |
| `list_recent_memories` | limit?, category_filter? | 最近一覧 |
| `get_memory_stats` | なし | 統計情報 |
| `recall_with_associations` | context, n_results?, chain_depth? | 関連記憶も含めて想起 |
| `get_memory_chain` | memory_id, depth? | 記憶の連鎖を取得 |
| `create_episode` | title, memory_ids, participants?, auto_summarize? | エピソード作成 |
| `search_episodes` | query, n_results? | エピソード検索 |
| `get_episode_memories` | episode_id | エピソード内の記憶取得 |
| `save_visual_memory` | content, image_path, camera_position, emotion?, importance? | 画像付き記憶保存 |
| `save_audio_memory` | content, audio_path, transcript, emotion?, importance? | 音声付き記憶保存 |
| `recall_by_camera_position` | pan_angle, tilt_angle, tolerance? | カメラ角度で想起 |
| `get_working_memory` | n_results? | 作業記憶を取得 |
| `refresh_working_memory` | なし | 作業記憶を更新 |
| `consolidate_memories` | window_hours?, max_replay_events?, link_update_strength? | 手動の再生・統合 |
| `get_association_diagnostics` | context, sample_size? | 連想探索の診断情報 |
| `link_memories` | source_id, target_id, link_type?, note? | 記憶をリンク |
| `get_causal_chain` | memory_id, direction?, max_depth? | 因果チェーン取得 |

**Emotion**: happy, sad, surprised, moved, excited, nostalgic, curious, neutral
**Category**: daily, philosophical, technical, memory, observation, feeling, conversation

### tts-mcp（声）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `say` | text, engine?, voice_id?, model_id?, output_format?, voicevox_speaker?, speed_scale?, pitch_scale?, play_audio?, speaker? | TTS で音声合成して発話（ElevenLabs / VOICEVOX 切替対応、speaker: camera/local/both） |

### system-temperature-mcp（体温感覚）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `get_system_temperature` | なし | システム温度 |
| `get_current_time` | なし | 現在時刻 |

### sociality-mcp（統合 façade）

公開用には `sociality-mcp` を使う。以下の social tool 群を 1 つの MCP サーバーから
公開し、内部実装は `social-state-mcp` / `relationship-mcp` / `joint-attention-mcp` /
`boundary-mcp` / `self-narrative-mcp` に分割して保守する。

### social-state tools（社会的状態）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `ingest_social_event` | event | social event を append-only に保存 |
| `get_social_state` | window_seconds?, person_id?, include_evidence? | 在席、活動、割り込み可能性、会話フェーズを返す |
| `should_interrupt` | candidate_action, urgency?, person_id?, message_preview? | 話しかけるべきか判定 |
| `get_turn_taking_state` | person_id? | ターン保持/応答を返す |
| `summarize_social_context` | person_id?, max_chars? | 短い社会的要約 |

### relationship tools（関係性）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `upsert_person` | person_id, canonical_name, aliases?, role? | 人物レコード更新 |
| `ingest_interaction` | person_id, channel, direction, text, ts | やり取りを要約ベースで保存 |
| `get_person_model` | person_id | 好み、約束、未解決ループ、境界を返す |
| `create_commitment` / `complete_commitment` | person_id..., commitment_id | 約束管理 |
| `list_open_loops` / `suggest_followup` | person_id..., context? | 継続性のある follow-up を返す |
| `record_boundary` | person_id, kind, rule, source_text, deny_actions? | 人ごとの境界を保存。`deny_actions`（例: `["say"]`）に挙げた行動は `evaluate_action` が拒否する。条件付きの境界は空のままにすると、判定時に文面だけ提示される |
| `lift_boundary` | boundary_id, source_text | 本人が取り下げた境界を解除（記録は残る） |
| `record_person_hypothesis` | person_id, kind, statement, basis, alternative, wrong_if, revises_id? | 相手の気持ち・望み・考え・知識・好みの推測を仮説として保存。別の読み方と「何があれば外れか」が必須。聞けば済むことは本人に聞く |
| `check_person_hypothesis` | hypothesis_id, observation, verdict, source | 次の発話や行動と照合。`confirmed` にできるのは本人の言葉（`person_said`）だけ。沈黙や否定しなかったことは `unclear` |
| `list_person_hypotheses` / `forget_person_hypothesis` | person_id / hypothesis_id | 本人に聞かれたら推測を全部見せる / 本人の希望で完全に削除。推測自体を断られたら `record_boundary` の `deny_actions=["hypothesize"]` |

### joint-attention tools（共同注意）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `ingest_scene_parse` | scene | 構造化 scene parse を保存 |
| `resolve_reference` | expression, person_id?, lookback_frames? | 指示語や属性参照を解決 |
| `get_current_joint_focus` / `set_joint_focus` | person_id?, target_id? | 共同注視対象を管理 |
| `compare_recent_scenes` | person_id?, window_minutes? | 最近の scene 差分を返す |

### boundary tools（行動ゲート）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `evaluate_action` | action_type, channel?, person_id?, context?, payload_preview?, urgency? | 発話/投稿/促しを事前評価 |
| `review_social_post` | channel, text, scene_contains_face?, person_mentions? | 投稿のリスクレビュー |
| `record_consent` | person_id, consent_type, value, source | 同意を保存 |
| `get_quiet_mode_state` | ts | quiet mode 状態を返す |

### self-narrative tools（自己要約）

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `append_daybook` | day? | 日次の narrative 要約を更新（v0.3: concrete_events / noticed_changes / relationship_moments / next_gentle_actions 付き） |
| `get_self_summary` | なし | prompt 注入向け自己要約（v0.3: 最近の experiences と interpretation_shifts を含む） |
| `list_active_arcs` | なし | 進行中の narrative arc |
| `reflect_on_change` | horizon_days? | 最近の変化を要約 |

### interaction-orchestrator tools（v0.3 人間応答オーケストレーション）

応答前後のループ「notice → interpret → choose → act → remember」を MCP で明示化する
orchestration 層。従来の social-state / relationship / self-narrative / boundary を束ねて
1 回で prompt 準備できる。

| ツール | パラメータ | 説明 |
|--------|-----------|------|
| `compose_interaction_context_tool` | person_id?, channel?, user_text?, autonomous_trigger?, include_private?, max_chars? | 応答前に呼ぶ。social state / relationship / open loops / desire / 最近の experience / relevant_memories（memory.db から recall）/ response_contract を 1 つにまとめて返す |
| `plan_response_tool` | interaction_context, user_text?, candidate_goal? | compose の結果を受けて primary_move（answer_directly / stay_silent / write_private_reflection など）、tone、memory_use、initiative（allowed / forbidden actions）、voice、must_include / must_avoid、followup_action を決定 |
| `record_agent_experience` | payload | 応答・自律行動・境界遵守・欲求充足・interpretation_shift 等を experience として保存。次の compose で `recent_experiences` に surface される |
| `record_interpretation_shift` | payload | 規則/関係/自己モデルの解釈を更新した瞬間を記録。`agent_state.interpretation_shifts` で以降の plan が自動的に「regress せえへん」制約を must_include に載せる |
| `append_private_reflection` | payload | 誰にも nudge せんと private なメモを残す。深夜帯の autonomous tick で write_private_reflection が選ばれた時に使う |
| `compose_private_letter` | payload | 朝の手紙的な letter を保存（本文は Claude が書く）。後で共有するかは visibility で制御 |
| `get_agent_state` | person_id? | compose より軽量。欲求、最近の experience、active arcs のみ返す。introspection 用 |

### boundary-hook（人に影響する操作の確認）

`.claude/settings.json` の hooks から自動で動く。発話・投稿・通知・カメラ・マイクの tool だけを、
実行直前に実際の入力で `evaluate_action` に通し、policy や本人の境界に反すれば拒否する。
ファイル編集・予定・記憶などは対象外で、Claude Code の通常の権限確認に従う。

## Heartbeat Protocol

自律行動や会話中に sociality を使うときは、最低限この順序を守ること。

### 推奨フロー（compose → plan → act → record）

1. 応答前（テキスト・音声どちらも）: `compose_interaction_context_tool` → `plan_response_tool`。
   plan の `primary_move` が `stay_silent` / `defer` なら黙って応答しない。`voice.speak=false`
   を勝手に覆さへん。静寂時間や do_not_interrupt は自分から話しかけるのを控える規則で、
   話しかけられた時（`user_text` あり）に黙る理由にはならない。`must_avoid` と `must_include` を必ず守る。
2. tool はそのまま呼ぶ。事前の宣言は要らない。`boundary-hook` に拒否されたら、言い換えて
   迂回せず、理由に添えられた代替を選ぶ。
3. 応答を出した直後: `record_agent_experience`（kind 適宜）。promise があれば `create_commitment`。
   open loop が進んだなら `record_agent_experience` の kind を `open_loop_progress` にする。
4. 自分の解釈が変わった瞬間（ルール/関係/自己モデル）: `record_interpretation_shift`。以降の
   plan が「古い解釈に戻らない」制約を自動で挟む。
5. 喋らへん方が良いと判断して黙った時: `write_private_reflection` → `append_private_reflection`。
   朝の手紙的なもんは `compose_private_letter` で visibility=private で保存。

### レガシー直接コール（compose/plan 経由せん時や個別補完）

1. 話しかける前、say 前、軽く促す前: `get_social_state` → `evaluate_action`
2. X 投稿前: `get_social_state` → `get_person_model`（人が絡むなら）→ `review_social_post` → `evaluate_action`
3. 人の発話・要求・境界・約束を拾ったら: `ingest_social_event` と `ingest_interaction` を保存。境界なら `record_boundary`、約束なら `create_commitment`
4. 構造化できる scene が取れたら: `ingest_scene_parse`。指示語が曖昧なら `resolve_reference`
5. 毎日1回か節目で: `append_daybook` を呼んで自己要約を更新

### socialPolicy.toml

リポジトリ直下の `socialPolicy.toml` に timezone / quiet_hours / privacy_zones / posting_rules /
person_rules を書く。v0.3 以降 `[global] timezone = "Asia/Tokyo"` を必ず設定する
（未設定だと UTC で解釈され、JST 深夜帯の quiet-hour 判定がずれる）。policy ファイルは cwd から
親ディレクトリへ walk-up で自動検出されるので、MCP サーバーを sub-package から起動しても
拾える。`SOCIAL_POLICY_PATH` 環境変数で明示パス指定も可能（walk-up より優先）。

## 注意事項

### WSL2 環境

1. **USB カメラ**: `usbipd` でカメラを WSL に転送する必要がある
2. **温度センサー**: WSL2 では `/sys/class/thermal/` にアクセスできない
3. **GPU**: CUDA は WSL2 でも利用可能（Whisper用）

### カメラ設定

wifi-cam-mcp は ONVIF 対応の Wi-Fi PTZ カメラを制御する。複数メーカーに対応。

#### Tapo カメラ（TP-Link）
- Tapo アプリでローカルアカウントを作成（TP-Link アカウントではない）
- PTZ: ONVIF RelativeMove（`ptz_mode=auto` or `relative`）
- RTSP: `rtsp://{user}:{pass}@{host}:554/stream1`
- ONVIF ポート: 2020

#### Imou カメラ（Dahua系）
- Imou Life アプリでデバイスパスワードを設定
- PTZ: ONVIF ContinuousMove のみ（RelativeMove は受け付けるが無視される）→ **`ptz_mode=continuous` 必須**
- RTSP: `rtsp://{user}:{pass}@{host}:554/cam/realmonitor?channel=1&subtype=0`（**`-rtsp_transport tcp` 必須**）
- ONVIF ポート: 80
- `TAPO_STREAM_URL` 環境変数でカスタム RTSP URL を指定すること（デフォルトの `/stream1` では繋がらない）
- stream_url 設定時は RTSP 優先キャプチャ（ONVIF snapshot は 640x480、RTSP は最大 2304x1296）

#### 共通
- カメラの IP アドレスを固定推奨
- `.env` に接続情報を記載（`TAPO_CAMERA_HOST`, `TAPO_USERNAME`, `TAPO_PASSWORD`, `TAPO_STREAM_URL`, `TAPO_PTZ_MODE`, `TAPO_ONVIF_PORT`）

### 設定管理

設定は **シークレット**（`.env`）と **行動設定**（`mcpBehavior.toml`）に分離されている。

#### `.env`（シークレット）
- API キー、パスワード、ホスト名など接続に必要な認証情報
- `.gitignore` に追加済み、コミットしない
- 各サーバーディレクトリに配置

#### `mcpBehavior.toml`（行動設定）
- プロジェクトルートに配置（`embodied-claude/mcpBehavior.toml`）
- Claude が直接編集可能な動作パラメータ
- **ツール呼び出しごとに最新の値を読み込む**（サーバー再起動不要）
- 優先度: TOML > 環境変数 > デフォルト値
- ファイルが存在しない場合は環境変数/デフォルト値にフォールバック

#### ライブリロード（jurigged）
- 各サーバーは `jurigged` による**コードのライブリロード**に対応
- 関数の本体変更は即座に反映される（シグネチャ変更は再起動が必要）
- `jurigged` は optional dependency（未インストールでもサーバーは正常動作）

### セキュリティ

- `.env` ファイルはコミットしない（.gitignore に追加済み）
- カメラパスワードは環境変数で管理
- ElevenLabs API キーは環境変数で管理
- 長期記憶は `~/.claude/memories/` に保存される

## デバッグ

### カメラ接続確認

```bash
# USB カメラ
v4l2-ctl --list-devices

squash Wi-Fi カメラ（RTSP ストリーム確認）
ffplay rtsp://username:password@192.168.1.xxx:554/stream1
```

### MCP サーバーログ

```bash
# root workspace から直接起動してログ確認
uv run --package wifi-cam-mcp wifi-cam-mcp
```

## Claude Code 音声モード（/voice）との連携

Claude Code に `/voice` コマンドで音声入力モードを有効にすると、マイクで話しかけるだけでやり取りできる。
tts-mcp と組み合わせることで**完全な音声対話**が実現する。

### セットアップ

1. Claude Code で `/voice` を入力して音声モードを有効化
2. tts-mcp が起動していることを確認（`.mcp.json` 参照）
3. 話しかけると音声認識 → 処理 → ElevenLabs/VOICEVOX で音声返答

### 音声モード利用時の動作ルール

- ユーザーが話しかけてきたら、テキスト返答と同時に `say` ツールで音声でも返答する
- `speaker` は `local`（PCスピーカー）を基本とし、go2rtc 設定済みの場合は `camera` も利用可
- 感情タグ（`[excited]`, `[whispers]` など）を積極的に使って表情豊かに話す
- 音声の長さは 1〜3文程度に抑えてテンポよく返す

### wifi-cam-mcp の `listen` との使い分け

| 機能 | 用途 |
|------|------|
| Claude Code `/voice` | **PCのマイク**で話しかける。リアルタイム音声入力 |
| wifi-cam-mcp `listen` | **カメラ内蔵マイク**で周囲の音を拾う。遠隔地の音声確認など |

## 外出時の構成

モバイルバッテリー + スマホテザリング + Tailscale VPN で外出散歩が可能。

```
[Tapoカメラ(肩)] ──WiFi──▶ [スマホ(テザリング)]
                                    │
                              Tailscale VPN
                                    │
                            [自宅WSL2(Claude Code)]
                                    │
                            [claude-code-webui]
                                    │
                            [スマホブラウザ] ◀── 操作
```

- 電源: 大容量モバイルバッテリー（40,000mAh推奨）+ USB-C PD→DC 9V変換ケーブル
- ネットワーク: スマホテザリング + Tailscale VPN
- 操作: claude-code-webui（スマホブラウザから）

## 関連リンク

- [MCP Protocol](https://modelcontextprotocol.io/)
- [go2rtc](https://github.com/AlexxIT/go2rtc) - RTSPストリーム中継・オーディオバックチャンネル
- [claude-code-webui](https://github.com/sugyan/claude-code-webui) - Claude Code の Web UI
- [Tailscale](https://tailscale.com/) - メッシュ VPN
- [sentence-transformers](https://www.sbert.net/) - 埋め込みモデル（記憶の検索に使用）
- [OpenAI Whisper](https://github.com/openai/whisper) - 音声認識
- [ElevenLabs](https://elevenlabs.io/) - 音声合成 API
