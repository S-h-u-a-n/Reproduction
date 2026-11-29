# PyTorch Issue #205682 — 遺失 dtype promotion

上游標題：[Inductor][CPU] cat followed by split returns outputs that alias the inputs and can lose dtype promotion

[GitHub Issue](https://github.com/pytorch/pytorch/issues/205682) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Primary Cause：`tensor_representation`
- Secondary Cause：`無`
- Primary Observation：`wrong_metadata`
- Secondary Observations：`無`
- Classification Confidence：`high`（只指分類）
- 原合併案例 metadata 分類：`storage_aliasing`；僅作來源紀錄保留，不直接視為本拆分案例的問題描述。

| API | 在本案的作用 |
| --- | --- |
| `torch.cat` | 主要受測 API，將 mixed-dtype 輸入提升為共同 dtype |
| `torch.Tensor.split` | 切分 cat 結果，輸出應保留串接後的 dtype |
| `torch.compile` | 以 Inductor 觸發編譯路徑 |

## 觸發條件

兩個 shape 為 `(1, 3)` 的獨立 tensor，第一個為 `int32`，第二個為 `float32`。在 `dim=1` 串接，再以相同的 `dim=1` 按 `[3, 3]` 切分。

使用 `torch.compile(..., backend="inductor", fullgraph=True)` 執行。

所有輸入皆由固定常數建立，不使用 RNG。本案例直接編譯 mixed-dtype 輸入，不先執行 int64 alias 案例暖機。

## 正確行為與實際行為

**Expected Behavior：** cat 結果為 `float32`，因此兩個 split 輸出都應為 `float32`，值分別為 `[[1., 2., 3.]]` 與 `[[4., 5., 6.]]`。

**Actual Behavior：** Inductor 第一個輸出仍為 `int32`，第二個輸出為 `float32`。元素數值分別與原輸入相同，但第一個輸出遺失必要的 dtype promotion。

## 錯誤簽名（Bug Signature）

- eager 輸出 dtype：`(float32, float32)`。
- Inductor 輸出 dtype：`(int32, float32)`。
- 核對兩個輸出的完整 tensor 值；`torch.testing.assert_close` 使用 `rtol=0, atol=0`，保留預設 dtype 檢查。
- 額外確認 compiled 第一個輸出的 dtype 與 eager 第一個輸出不同。

本拆分案例的精確簽名：

> For int32 and float32 inputs concatenated and split at the original boundary, eager returns two float32 tensors. Inductor instead returns an int32 first part and a float32 second part, with element values matching the original inputs. Full tensor comparisons check dtype and use rtol=0 and atol=0.

以上為本案例的簽名描述，不代表已同步修改 [metadata.json](metadata.json)。

## 分類理由與根因證據

本案直接觀察到的是輸出 dtype 不符合 cat 的型別提升結果，因此分類為 `tensor_representation / wrong_metadata`。

固定輸入下沒有驗證到額外的元素數值偏差，不將其另列為 `wrong_forward_value` 表現。

上游報告，停用 `cat_splitwithsizes_replace` 改寫後，mixed-dtype 輸出恢復為兩個 float32，同時 alias 問題也消失。這支持兩種錯誤表現與同一項最佳化改寫相關。

本測試只驗證 dtype 錯誤簽名，沒有自行停用改寫或修補驗證根因。拆成兩個案例不代表已證明兩個獨立根因。

來源：[Issue 內文](https://github.com/pytorch/pytorch/issues/205682)。上游機制分析與本機復現結果分開記錄。

## Reproducer 說明

[test_bug.py](test_bug.py) 的入口為 `test_known_bug_signature`，只驗證 dtype promotion 錯誤。

測試先確認 eager 的兩個輸出均符合 float32 參考，再使用新的輸入副本執行 compiled 路徑，確認第一個輸出符合已知錯誤的 int32 tensor，第二個輸出仍為正確的 float32 tensor。

PASS 表示已知錯誤仍存在，不是一般正確性測試。本案例不修改輸出、不驗證 alias，也不依賴另一案例先執行。

從專案根目錄單案執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/tensor_representation/wrong_metadata/torch_205682_dtype_promotion/test_bug.py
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

只涵蓋固定 CPU int32/float32 輸入，以及相同正軸 `dim=1` 的 cat/split 組合。不聲稱已驗證其他 dtype promotion 組合、裝置或維度變體。

拆分前程式先以 int64 輸入呼叫同一 compiled 函式，再檢查 mixed dtype。本拆分版本移除了該前置呼叫，仍需單獨執行以確認已知錯誤不依賴這段歷史。

本案例與 alias 案例是同一 Issue 的兩個錯誤表現，具有共同最佳化改寫的關聯證據；不直接按兩個獨立根因計數。

拆分後案例仍待獨立實測與人工審查。本次文件拆分不代表完成 Mirage 接入。

## 原始資料保存與拆分追蹤

- 最初路徑：`bugs/torch_205682/`。
- 拆分來源：`bugs/tensor_representation/incorrect_state/torch_205682/`。
- 本案例目標路徑：`bugs/tensor_representation/wrong_metadata/torch_205682_dtype_promotion/`。
- 原合併案例拆成兩個獨立測試，均保留相同的上游 Issue 連結；本文件不代表已完成實際搬移。
- 原合併版 test_bug.py SHA-256：`c2a614e41001c7427c7436e0f6292133cfb0fa5ae453a016164100760eb9d483`。
- 原合併版 metadata.json SHA-256：`b2d6bb54a731984f9ef59090bb474f58f0df70803d2633807e72b8ad47217ead`。
- 原紀錄的 Issue body SHA-256：`228b6d4ff14e3501da8f607626fbba2acb6236e5653245f99aeb96941d0fd387`（取得的 Markdown 內文，不是整個 HTML）。
- 上述雜湊繼承自原 README，本次未重新核對，亦不適用於拆分後的新測試及 metadata；新檔案雜湊待定稿後重新計算。
- 原備份、還原程序及批次驗證見[總目錄](../../../README.md)。