# 卒論用 Checkpoint 棚卸し（2026-12-18 JST）

既存保存物のみから調査。85ディレクトリ（診断・予測出力・事前学習・後輩の実験も含む）、155 checkpointパス、1,756履歴行を登録。独立した実験数とは異なる。重複・再開前の保存物も含むため単純加算しない。E.1iは完了epoch 0〜10のスナップショット。実行中のlatestはファイル存在のみ確認。

|実験|mIoU最高epochの保存|Small7最高epochの保存|CP9最高epochの保存|latest|履歴行|補正|
|---|---|---|---|---|---:|---|
|SJNet3_48|90|なし(77)|90|なし|101|不明|
|8ch Step4.5_v2|61|なし(66)|なし(80)|なし|90|A|
|C1b|9|なし(16)|なし(13)|あり|29|不明|
|C2|18|18|18|あり|31|A|
|E.1a|8|なし(7)|なし(15)|あり|31|A|
|E.1b|15|なし(29)|なし(13)|あり|31|A|
|E.1c|16|なし(24)|16|あり|31|A|
|E.1d|7|なし(25)|なし(29)|あり|31|A|
|E.1e|14|なし(10)|14|あり|31|A|
|E.1f|34|18|18|あり|44|A|
|E.1g|28|10|17|あり|54|A|
|E.1h|15|21|21|あり|31|D|
|E.1i（途中）|8|9|10|あり|11|D|

「なし」は調査した正式run直下の学習済み重みで該当epochなし。A=両高さ補正ON、D=両OFF。歴史的監査にない条件はunknown。旧ログの丸め値で得た最高epochは候補であり同点・丸め誤差があり得る。保存epochとnext_epochは別列。全履歴行は必ずしも連続した全epochではなく、再開時の重複もある。

## 優先順位

- E.1hは補正OFFで選んだSmall7最高44.2916%（21）を保存済み。最も直接的に再利用できる。E.1iは途中でSmall7 42.0019%（9）、CP9 41.9143%（10）、mIoU 52.2526%（8）。実験完了値ではない。
- E.1f/gのSmall7・CP9専用bestは補正ON選択。OFFでの再評価候補として有用。ただしDで全epochから選んだbestとは言えない。
- E.1a〜eのmIoU bestはH.0dでOFF評価済み。Small7もその同じcheckpointで取得できるため、**mIoU選択固定のSmall7比較なら再学習不要**。E.1c/eのCP9最高epochはmIoU bestと一致（歴史条件A）。
- 8ch Step4.5_v2では正式runのcheckpointはbest_valのみ。保存epoch61、OFF 54.3047%。Small7最大39.3143%（epoch66）、CP9最大41.3333%（epoch80）は旧補正ONの丸め済み履歴。該当重みは未発見。旧Step4.5、resume、SJNetl3系は別runで代替扱いしない。outputの4 ZIPは予測ラベル出力でcheckpoint拡張子のメンバーなし。
- C2は3指標の履歴上最高epochが18で一致。H.0d再現性の保留（traffic-sign）を維持。D2 Hard/SoftはC2の同じ重みからの推論経路で独立学習ではない。既存OFF結果を参照。
- 古いモデルの一部はbest_valのみでログなし。CPU metadataにepochはあってもSmall7最高や学習条件を復元できない。公式点単位評価の同等性・実行可能性は未検証。

## 利用上の注意・収録範囲

checkpoint_inventory.csvはCPU FakeTensorMode+mmapでメタデータだけ取得した。キー存在は状態が復元可能という実証ではない。選択基準はselectionキーと既存runの保存方式・履歴から確認できる範囲。thesis_reusability.csvのAは履歴最大epochと重みキーありの保存物が一致、Bは履歴のみ、Cは別基準のbestのみ、Dはなし、Eは不明。古いログの重複epochや実装が不明なものはAでも厳密な重み照合未実施。再学習が必要なのは失われた最高epochの重みが必要な場合やDによる全学習期間のbest選択が必要な場合。現存重みのD評価だけなら不要。Aのクラス別IoUからDを推定していない。

metric_history_inventory.csvは主にJSON、metrics.jsonl、旧log、過去auditから抽出した行。全19クラスがある行でSmall7/CP9/CP5を等重み算出。D5のStage2は保存validation_epoch JSONを補足収録（学習履歴行と併存）。率は0〜1、off_at_saved_miou_pctのみ百分率。Loss内訳・CP/Coverage・TBなどは元ファイルとinventoryのfiles列を参照。全ログ形式の完全パース・TBのみの履歴復元・全sourceの実行時条件監査は未実施。config比較は保存設定を構造化して格納し既存監査を補助利用、不明はunknown。encoder事前学習はタスク指標が違うためセグメンテーションの順位から除外。事前学習のstage1個別実験はinventoryとcheckpoint一覧に補足した。

## 次工程
まずE.1h/iのD選択Small7と、現存mIoU bestの同一checkpoint Small7を別表で比較。E.1f/gの群別bestに対する高さ補正OFF再評価はユーザー承認後。比較の目的が厳密にDで選んだ全期間Small7最高なら、その選択に対応する重みがない過去実験を再学習候補とする。
