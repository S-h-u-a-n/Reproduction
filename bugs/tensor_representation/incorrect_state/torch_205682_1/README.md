# PyTorch Issue #205682 — 輸出錯誤 alias 輸入

上游標題：[Inductor][CPU] cat followed by split returns outputs that alias the inputs and can lose dtype promotion

[GitHub Issue](https://github.com/pytorch/pytorch/issues/205682) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Primary Cause：`tensor_representation`
- Secondary Cause：`無`
- Primary Observation：`incorrect_state`
- Secondary Observations：`無`
- Classification Confidence：`high`（只指分類）
- 原合併案例 metadata 分類：`storage_aliasing`；保留為來源紀錄。

| API | 在本案的作用 |
| --- | --- |
| `torch.cat` | 主要受測 API，串接兩個獨立輸入 |
| `torch.Tensor.split` | 按原長度切分 cat 結果，與 cat 共同觸發最佳化 |
| `torch.compile` | 以 Inductor 觸發編譯路徑 |
| `torch.Tensor.add_` | 修改第一個輸出，觀察是否連帶修改原輸入 |

## 觸發條件

兩個 shape 為 `(1, 3)`、dtype 為 `int64` 的獨立 tensor，在 `dim=1` 串接後，以相同的 `dim=1` 按 `[3, 3]` 切分。

使用 `torch.compile(..., backend="inductor", fullgraph=True)` 執行，再對第一個輸出呼叫 `add_(10)`。

所有輸入皆由固定常數建立，不使用 RNG。

## 正確行為與實際行為

**Expected Behavior：** split 輸出是 cat 結果的 view，不應 alias 原始輸入。對第一個輸出加上 10 後，輸出變為 `[[11, 12, 13]]`，原輸入仍應維持 `[[1, 2, 3]]`。

**Actual Behavior：** Inductor 第一個輸出的初始值正確，但修改該輸出後，第一個原始輸入也變成 `[[11, 12, 13]]`。

## 錯誤簽名（Bug Signature）

- eager：修改第一個輸出後，輸出為 `[[11, 12, 13]]`，輸入仍為 `[[1, 2, 3]]`。
- Inductor：修改第一個輸出後，輸出與第一個輸入均為 `[[11, 12, 13]]`。
- 完整 tensor 比較使用 `rtol=0, atol=0`，並確認 compiled 輸入不再等於原始值。

本拆分案例的精確簽名：

> The compiled first split initially matches its source values. Adding 10 to that output changes the original input from [[1, 2, 3]] to [[11, 12, 13]], while the equivalent eager operation leaves its input unchanged. Exact int64 tensor comparisons use rtol=0 and atol=0.

以上為本案例的簽名描述，不代表已同步修改 [metadata.json](metadata.json)。

## 分類理由與根因證據

本案違反輸出與原始輸入之間的 alias 語義，造成原輸入狀態被非預期修改，因此分類為 `tensor_representation / incorrect_state`。

上游報告，停用 `cat_splitwithsizes_replace` 改寫後，輸出寫入不再影響原輸入，且 mixed-dtype promotion 也恢復正常。這支持兩種錯誤表現與同一項最佳化改寫相關。

本測試只驗證 alias 錯誤簽名，沒有自行停用改寫或修補驗證根因。拆成兩個案例不代表已證明兩個獨立根因。

來源：[Issue 內文](https://github.com/pytorch/pytorch/issues/205682)。上游機制分析與本機復現結果分開記錄。

## Reproducer 說明

[test_bug.py](test_bug.py) 的入口為 `test_known_bug_signature`，只驗證輸出錯誤 alias 原輸入的表現。

測試先執行 eager 控制組，再使用新的輸入副本執行 compiled 路徑，透過修改輸出後檢查輸入的完整值確認錯誤，不依賴內部的 `torch._C._is_alias_of`。

PASS 表示已知錯誤仍存在，不是一般正確性測試。本案例不包含 mixed-dtype 檢查，也不需要另一案例的執行歷史。

從專案根目錄單案執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/tensor_representation/incorrect_state/torch_205682_alias/test_bug.py
```

## 版本與驗證證據

以下環境與紀錄繼承自拆分前 README，僅作歷史證據，不代表本拆分版本已完成驗證。

- 原案例實測：PyTorch `2.15.0+cpu`，git `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`。
- Python `3.14.10`、pytest `9.0.1`、`Linux-7.3.5-arch1-1-x86_64-with-glibc2.44`、CPU `AVX512`。
- 原 metadata 環境：`{"torch": "2.15.0+cpu", "python": "3.14.10", "platform": "linux_x86_64", "device": "cpu"}`。
- 原合併案例 metadata 紀錄：runs=10、passes=10、review=pending；不得直接計為拆分後案例的十次通過紀錄。
- 原搬移驗證：原始整批 100 passed；暫存新結構整批 100 passed；正式搬移後 100 passed, 7 warnings。每階段一次，沿用 compiler cache，非十次隔離／冷編譯；均早於本次拆分。
- 本拆分版本：尚未取得獨立執行結果，尚未完成十次獨立驗證。
- 上游報告 CPU `2.15.0+cpu` 與 `2.16.0.dev20261118+cpu` 可復現；這是上游紀錄，不是本拆分版本的實測結果。
- 第一個修復版本：`unknown`。

## 限制與待確認事項

只涵蓋固定 CPU int64 輸入、第一個輸出的寫入，以及相同正軸 `dim=1` 的 cat/split 組合。不聲稱已驗證第二個輸出的 alias、其他 dtype、裝置或維度變體。

本案例與 dtype promotion 案例是同一 Issue 的兩個錯誤表現，具有共同最佳化改寫的關聯證據；不直接按兩個獨立根因計數。

拆分後案例仍待獨立實測與人工審查。本次文件拆分不代表完成 Mirage 接入。

## 原始資料保存與拆分追蹤

- 最初路徑：`bugs/torch_205682/`。
- 拆分來源：`bugs/tensor_representation/incorrect_state/torch_205682/`。
- 本案例目標路徑：`bugs/tensor_representation/incorrect_state/torch_205682_alias/`。
- 原合併案例拆成兩個獨立測試，均保留相同的上游 Issue 連結；本文件不代表已完成實際搬移。
- 原合併版 test_bug.py SHA-256：`c2a614e41001c7427c7436e0f6292133cfb0fa5ae453a016164100760eb9d483`。
- 原合併版 metadata.json SHA-256：`b2d6bb54a731984f9ef59090bb474f58f0df70803d2633807e72b8ad47217ead`。
- 原紀錄的 Issue body SHA-256：`228b6d4ff14e3501da8f607626fbba2acb6236e5653245f99aeb96941d0fd387`（取得的 Markdown 內文，不是整個 HTML）。
- 上述雜湊繼承自原 README，本次未重新核對，亦不適用於拆分後的新測試及 metadata；新檔案雜湊待定稿後重新計算。
- 原備份、還原程序及批次驗證見[總目錄](../../../README.md)。