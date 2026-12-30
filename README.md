# Mirage PyTorch Benchmark

這裡收集了 PyTorch 的已知 bug，每個 bug 都附一支能重現它的小測試。目前有 **101 個案例**，來自 98 個 GitHub issue。

> **測試通過（PASS）代表 bug 還在**，不代表 PyTorch 是正確的。

## 快速開始

先安裝並啟動 [Docker](https://www.docker.com/products/docker-desktop/)，然後在專案根目錄執行：

```bash
./run.sh 197448    # 跑一個案例
./run.sh           # 跑全部案例
./run.sh verify    # 只檢查 metadata 格式，不跑測試
```

第一次執行會自動建立測試環境，需要幾分鐘；之後會直接沿用。

有些 issue 拆成兩個案例：`./run.sh 205682` 會兩個都跑，`./run.sh 205682_1` 只跑第一個。

### 不使用 Docker

如果專案裡有 `.venv`，`run.sh` 會優先使用它。環境需要 Linux x86-64、Python 3.14.10、PyTorch 2.15.0+cpu、pytest 9.0.1、NumPy 和 C++ 編譯器。

### 更換環境版本

修改 `Dockerfile` 後，要刪掉舊環境才會重新建立：

```bash
docker image rm mirage215
```

## 案例放在哪裡

```
bugs/<原因>/<症狀>/torch_<issue 編號>/
├── test_bug.py      重現 bug 的測試
├── metadata.json    案例的基本資料
└── README.md        案例的詳細說明
```

**原因**分成兩類：

- `tensor_representation`（63 個）：tensor 的形狀、記憶體排列、共用記憶體或型別等出錯
- `training_state`（38 個）：梯度計算、optimizer 或 checkpoint 等訓練過程出錯

**症狀**分成七種：

| 症狀 | 意思 | 案例數 |
| --- | --- | ---: |
| `wrong_forward_value` | 計算結果錯誤 | 23 |
| `wrong_gradient` | 梯度錯誤 | 22 |
| `unexpected_exception` | 不該報錯卻報錯 | 20 |
| `incorrect_state` | 操作後留下錯誤的狀態 | 19 |
| `wrong_metadata` | 數值以外的資訊錯誤，例如形狀或型別 | 10 |
| `missing_exception` | 該報錯卻沒報錯 | 6 |
| `wrong_optimizer_update` | optimizer 更新參數時出錯 | 1 |

所有案例的清單和分類規則見 [bugs/README.md](bugs/README.md)。

## metadata.json 怎麼填

| 欄位 | 內容 | 可以多個？ |
| --- | --- | --- |
| `schema_version` | 格式版本，目前是 `2` | 否 |
| `bug_id` | 案例名稱，與資料夾同名 | 否 |
| `issue_url` | GitHub issue 網址 | 否 |
| `target_api` | 相關的 API，寫完整名稱 | **是**，至少一個 |
| `primary_category` | 最主要的出錯機制 | 否 |
| `tags` | 其他相關的機制或細節 | **是**，可以留空 |
| `bug_type` | 症狀，與症狀資料夾同名 | 否 |
| `expected_behavior` | 正確時應該怎樣 | 否 |
| `bug_signature` | 實際上錯成怎樣 | 否 |
| `verification` | 跑了幾次、通過幾次、是否經過人工審核 | 否 |

`primary_category` 只能從這十個選：`tensor_layout`、`storage_aliasing`、`tensor_metadata`、`materialization`、`autograd`、`checkpointing`、`graph_lifecycle`、`optimizer_state`、`compilation`、`other`。

所有案例共用的執行環境寫在 [bugs/environment.json](bugs/environment.json)。

## 驗證案例

每個案例要在**全新的程序**裡跑十次，每次都要看到 `1 passed`。跳過（skip）或逾時都不算成功。

```bash
for i in {1..10}; do ./run.sh 192639 || break; done
```

目前所有案例的次數都已歸零，等待重新執行和人工審核。

## 修改前請注意

- 請用 `run.sh` 執行。改變測試的路徑或載入方式，可能會影響結果。
- 不同 CPU 支援的指令集不同，少數案例的結果可能因此有差異。
- `200925`、`201970`、`204188` 要照原本的順序執行每一步，不能只留最後一步。
- `204407` 必須保留 `conj().imag` 產生的特殊 view，換成一般 tensor 就不是同一個測試。
- `199350` 會檢查 PyTorch 的內部細節，換版本可能失效。
- `203866` 需要本機網路位址，曾因無法解析而失敗。
