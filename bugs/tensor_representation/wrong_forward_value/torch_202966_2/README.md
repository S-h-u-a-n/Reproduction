# PyTorch Issue #202966_2 — Parameter Gradient Disconnection

上游標題：`kl_divergence(Wishart, Wishart)` is wrong for batched distributions and has no gradient with respect to the parameters of `p`

[GitHub Issue](https://github.com/pytorch/pytorch/issues/202966) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Case ID：`torch_202966_parameter_gradients`
- Primary Cause：`training_state`
- Primary Observation：`wrong_gradient`
- Classification Confidence：`high`（只指分類）
- 原合併 metadata 分類：`autograd`；此處保留歷史紀錄，不代表已修改 metadata。
- `wrong_gradient` 在本案具體表示梯度連線缺失、回傳 `None`，不是非零梯度的數值誤差。
- 本案只測參數梯度斷連；batch 縮減錯誤已拆成另一個獨立 Case。

| API | 在本案的作用 |
| --- | --- |
| `torch.distributions.kl_divergence` | 主要受測 API |
| `torch.distributions.Wishart` | 建立具有可微參數的單筆 Wishart 分布 |
| `torch.autograd.grad` | 檢查 KL 是否連接到 p 的參數 |
| `torch.digamma`、`torch.mvlgamma` | 建立可微的解析 KL 參考 |

## 觸發條件

使用單筆 Wishart 分布計算 KL，讓 `p` 的 df 與 covariance 對角元素要求梯度。

- `p.df = 6`。
- `p.covariance_matrix = diag([1.4, 2.0, 2.5])`。
- `q.df = 5`，`q.covariance_matrix = I_3`。
- 使用 CPU、`float64`，沒有 batch 維度。
- 參數使用固定數值，不進行隨機取樣。

使用單筆分布是為了隔離梯度斷連問題，避免混入批次 KL 數值錯誤。

## 正確行為與實際行為

**Expected Behavior：** 單筆 KL 數值符合解析公式，並與 p 的 df、covariance 對角元素保持 autograd 連線。本案固定參數下，兩組參考梯度皆有限且非零。

**Actual Behavior：** 單筆 KL 數值正確，結果也具有 `requires_grad=True`，但對原始 df 與 covariance 對角參數呼叫 `torch.autograd.grad(..., allow_unused=True)` 時，兩組梯度皆為 `None`。

`None` 表示結果未連接到指定參數，不等同於數學導數為零。

## 錯誤簽名（Bug Signature）

測試同時確認：

1. 單筆 KL 符合解析公式。
2. KL 結果具有 `requires_grad=True`。
3. 實際 df 梯度為 `None`。
4. 實際 covariance 對角參數梯度為 `None`。
5. 解析公式對上述參數的梯度皆有限，且每組至少有一個非零元素。
6. 解析 df 梯度符合對實際單筆 KL 做中央有限差分的結果。

容差：

- KL 數值：`rtol=1e-10`、`atol=1e-10`。
- df 有限差分：`h=1e-4`，比較使用 `rtol=1e-6`、`atol=1e-7`。

本 Case 的簽名描述如下；這是拆分後的文件說明，不宣稱已寫入 metadata：

> Unbatched Wishart KL matches the analytical value and requires grad, but autograd returns None for both p.df and the learnable covariance diagonal. Analytical parameter gradients are finite and nonzero. The analytical df derivative agrees with central finite differences of the actual unbatched KL.

## 分類理由與根因證據

上游指出，通用 ExponentialFamily KL 實作使用：

```python
np.detach().requires_grad_()
```

重新建立 p 的自然參數。

這些自然參數雖然可以參與新的梯度計算，但已與使用者提供的原始參數斷開。因此，KL 結果可以具有 `requires_grad=True`，同時無法把梯度傳回原始 df 或 covariance 參數。

本案涉及 autograd 計算圖連線，分類為 `training_state`。

來源：[Issue 內文](https://github.com/pytorch/pytorch/issues/202966)。根因說明來自上游分析；本測試驗證梯度缺失與參考導數，不宣稱已自行修補驗證根因。

## Reproducer 說明

[test_202966_parameter_gradients.py](test_202966_parameter_gradients.py) 的入口為：

```python
test_issue_202966_parameter_gradients
```

使用單筆分布，先確認 KL 數值正確，再檢查參數梯度斷連，並以解析梯度及實際 KL 的 df 有限差分作為對照。

PASS 表示已知梯度斷連仍存在，不是一般正確性測試。此檔案不檢查 batch 縮減錯誤。

採用以下建議目錄時，可從專案根目錄執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/training_state/wrong_gradient/torch_202966_parameter_gradients/test_202966_parameter_gradients.py
```

## 版本與驗證證據

- 上游報告環境：PyTorch `2.15.0+cpu`、Python `3.13`、Linux、CPU。
- 原合併 README 記錄的本機環境：PyTorch `2.15.0+cpu`、Python `3.14.10`、pytest `9.0.1`。
- 原合併 metadata 記錄：runs=10、passes=10、review=pending。
- 上述本機紀錄屬於拆分前的合併測試，不直接算作本檔案的驗證結果。
- 拆分版本的 df 有限差分改為使用實際單筆 KL；原合併版本使用解析公式。
- 拆分後單次執行與十次獨立執行：待補充。
- 第一個修復版本：`unknown`。

## 限制與待確認事項

- 只涵蓋 CPU、float64、固定單筆 Wishart 及固定 q。
- covariance 以可微對角向量建立，未檢查完整矩陣的非對角方向。
- 未檢查 q 參數梯度、高階導數、其他裝置或 dtype。
- 有限差分只交叉驗證 df 導數；未對 covariance 對角元素逐一做有限差分。
- 不將同一上游 issue 的 batch 縮減錯誤視為本 Case 已驗證。

## 原始資料保存與拆分追蹤

- 原合併目錄：`bugs/tensor_representation/wrong_forward_value/torch_202966/`
- 建議拆分目錄：`bugs/training_state/wrong_gradient/torch_202966_parameter_gradients/`
- 同一上游 issue 拆為兩個獨立缺陷 Case；本案計為其中一個。
- 拆分後檔案內容已不同，不沿用原 test_bug.py 或 metadata.json 的 SHA-256。
- 新 metadata、檔案雜湊及執行紀錄：待建立。