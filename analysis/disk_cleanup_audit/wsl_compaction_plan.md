# C:への回収手順（調査のみ・今は実行しない）

Windows 11 Education 10.0.26300.10248、WSL 2.6.3.0、Ubuntu WSL2、NTFS。レジストリBasePath：
`C:\Users\ns\AppData\Local\wsl\{5f75670d-2d26-4209-b3fc-12e2169c6809}\ext4.vhdx`
Length 356292493312 bytes、DrvFSの695883776ブロック×512も331.823 GiB。属性ArchiveのみでSparseFile/Compressedなし。NTFS割当も約331.82 GiBと推定。fsutil file layoutは権限拒否で独立した精密値は未取得。sparseVhd指定は確認できず。NTFSスパース属性とVHDXの動的拡張は別。仮想容量約1 TiBとファイル長から動的拡張と整合するがヘッダ未検査。

## 承認後に限る手順
1. 学習・待機・他ユーザーの作業が全て停止できる保守時間を確保。現在ローカルにC:以外の退避先を確認できないため、まず外部ストレージを用意。現サイズなら約332 GiBより余裕を持って400 GiB以上を推奨。管理者PowerShellから全WSL利用アプリを閉じ、wsl --shutdown、wsl --export Ubuntu <別媒体の新規パス.vhdx> --vhd でバックアップし、読出し・復旧手段を確認。C:内での複製は不可。承認された候補の整理はバックアップ後のみ。
2. 整理後に必要ならUbuntu内で破棄通知対応を確認してから管理者が空き領域のTRIMを検討。ゼロ埋めはC:枯渇の危険があり行わない。再度全ディストリの作業を終了し、Windowsで wsl --shutdown 後 wsl -l -v で全停止を確認。VS CodeやDockerの自動再接続も避ける。
3. diskpart.exe は存在。管理者権限でDiskPartを開き、select vdisk file="<上記の実パス>" → detail vdisk。正しいUbuntuの動的拡張ディスクで切断済みと確認できた場合のみ compact vdisk → exit。固定型・使用中・対象不一致・エラー時は中止。Optimize-VHD は現PowerShellで検出できず前提にしない。設定変更・登録解除は不要。
4. C:空きとVHDX長の前後差を記録。Ubuntu起動後、dfと元データ、latest、キャッシュ、検証ファイルを再確認。学習復旧は別承認。

圧縮のみの必要作業領域と時間はMicrosoftの固定保証なし。C:にも通常の余裕（運用目安20 GiB以上）を確保してから計画。圧縮数十分〜数時間、バックアップ別途1〜数時間の保守枠を想定（未実測）。電源断・強制中断を避ける。今回停止・TRIM・export・圧縮は一切未実施。

Microsoft Learn: [WSLの停止とエクスポート](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)、[DiskPart権限](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/diskpart)、[compact vdiskの適用条件](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/compact-vdisk)。
