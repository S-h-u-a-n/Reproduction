# PyTorch Issue #202966_1 — Batched KL Reduction

上游標題：`kl_divergence(Wishart, Wishart)` is wrong for batched distributions and has no gradient with respect to the parameters of `p`

[GitHub Issue](https://github.com/pytorch/pytorch/issues/202966) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Case ID：`torch_202966_batch_reduction`
- Primary Cause：`tensor_representation`
- Primary Observation：`wrong_forward_value`
- Classification Confidence：`high`（只指分類）
- 原合併 metadata 分類：`autograd`；此處保留歷史紀錄，不代表已修改 metadata。
- 本案只測 batch 縮減錯誤；參數梯度斷連已拆成另一個獨立 Case。

| API | 在本案的作用 |
| --- | --- |
| `torch.distributions.kl_divergence` | 主要受測 API；比較批次與逐筆 KL |
| `torch.distributions.Wishart` | 建立固定參數的 Wishart 分布 |
| `torch.digamma`、`torch.mvlgamma` | 計算解析 KL 參考值及已知錯誤公式 |

## 觸發條件

使用具有 batch shape `(5,)`、event shape `(3, 3)` 的 Wishart 分布 `p`，對單筆 Wishart 分布 `q` 計算 KL divergence。

- `p.df` 固定為 `[4, 6, 10, 20, 50]`。
- `p` 的 covariance_matrix 為五組固定的正定對角矩陣。
- `q.df = 5`，`q.covariance_matrix = I_3`。
- 使用 CPU、`float64`，不進行隨機取樣。
- 觸發本案不需要使用者提供的參數設定 `requires_grad=True`。

## 正確行為與實際行為

**Expected Behavior：** 批次 KL 的每個元素應等於對應的逐筆 KL，並符合 Wishart KL 的解析公式。

**Actual Behavior：** df 相關項目錯誤地跨 batch 維度加總，使每個 batch 元素受到其他元素的 df term 影響；逐筆 KL 仍符合解析公式。

## 錯誤簽名（Bug Signature）

令 `reference[k]` 為第 k 筆的解析 KL，`df_term[k]` 為測試中計算的 df 相關項目，已知錯值為：

```python
buggy = reference + df_term - df_term.sum()
```

測試同時確認：

1. 逐筆 KL 組成的向量符合解析參考值。
2. 批次 KL 符合上述完整錯值向量。
3. 批次 KL 不符合解析參考值。

KL 比較使用 `float64`，`rtol=1e-10`、`atol=1e-10`。

本 Case 的簽名描述如下；這是拆分後的文件說明，不宣稱已寫入 metadata：

> Batched Wishart KL matches reference + df_term - df_term.sum(), while independent unbatched calls match the analytical reference. The batched result differs from the correct reference. Float64 KL comparisons use rtol=1e-10 and atol=1e-10.

## 分類理由與根因證據

上游指出，通用 ExponentialFamily KL 實作以 event rank 決定每個自然參數項目的縮減維度。

Wishart 的矩陣自然參數具有兩個 event 維度，但 df 相關自然參數沒有 event 維度。對兩者一律縮減最右側兩個維度，會把 df term 的 batch 維度也加總。

因此，本案主要涉及 batch/event 維度語義處理錯誤，分類為 `tensor_representation`。

來源：[Issue 內文](https://github.com/pytorch/pytorch/issues/202966)。根因說明來自上游分析；本測試驗證輸出與指定錯誤公式一致，不宣稱已自行修補驗證根因。

## Reproducer 說明

[test_202966_batch_reduction.py](test_202966_batch_reduction.py) 的入口為：

```python
test_issue_202966_batch_reduction
```

使用固定輸入、逐筆計算對照及解析公式，沒有 RNG 或抽樣估計。

PASS 表示批次縮減的已知錯誤仍存在，不是一般正確性測試。此檔案不檢查參數梯度斷連。

採用以下建議目錄時，可從專案根目錄執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/tensor_representation/wrong_forward_value/torch_202966_batch_reduction/test_202966_batch_reduction.py
```

## 版本與驗證證據

- 上游報告環境：PyTorch `2.15.0+cpu`、Python `3.13`、Linux、CPU。
- 原合併 README 記錄的本機環境：PyTorch `2.15.0+cpu`、Python `3.14.10`、pytest `9.0.1`。
- 原合併 metadata 記錄：runs=10、passes=10、review=pending。
- 上述本機紀錄屬於拆分前的合併測試，不直接算作本檔案的驗證結果。
- 拆分後單次執行與十次獨立執行：待補充。
- 第一個修復版本：`unknown`。

## 限制與待確認事項

- 只涵蓋 CPU、float64、單一 batch 維度、固定對角正定矩陣及固定 q。
- 未驗證非對角矩陣、多維 batch、Python scalar df、其他 broadcasting 組合、裝置或 dtype。
- 解析參考仍使用 PyTorch 的特殊函數，並非獨立高精度數學函式庫。
- 不將同一上游 issue 的參數梯度斷連視為本 Case 已驗證。

## 原始資料保存與拆分追蹤

- 原合併目錄：`bugs/tensor_representation/wrong_forward_value/torch_202966/`
- 建議拆分目錄：`bugs/tensor_representation/wrong_forward_value/torch_202966_batch_reduction/`
- 同一上游 issue 拆為兩個獨立缺陷 Case；本案計為其中一個。
- 拆分後檔案內容已不同，不沿用原 test_bug.py 或 metadata.json 的 SHA-256。
- 新 metadata、檔案雜湊及執行紀錄：待建立。