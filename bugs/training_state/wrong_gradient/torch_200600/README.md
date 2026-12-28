# PyTorch Issue #200600

上游標題：`torch.linalg.solve`'s backward drops the matrix's forward-mode tangent when run without `create_graph` (forward-over-reverse is silently wrong)

[GitHub Issue](https://github.com/pytorch/pytorch/issues/200600) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Primary Cause：`training_state`
- Secondary Cause：`無`
- Primary Observation：`wrong_gradient`
- Secondary Observations：`無`
- Classification Confidence：`high`（只指分類）
- 原始 metadata 分類：`autograd`；保留原文，不覆寫。

| API | 在本案的作用 |
| --- | --- |
| `torch.linalg.solve` | 主要受測 API |
| `torch.autograd.forward_ad` | 共同觸發、狀態／表示操作或參考 API；範圍限於本案測試 |

## 觸發條件

forward-over-reverse，backward 的 create_graph=False。

## 正確行為與實際行為

**Expected Behavior：** 兩個 tangent 分別 -0.25、0.25。

**Actual Behavior：** 一個 tangent 消失、另一個只剩一半。

## 錯誤簽名（Bug Signature）

一個 tangent 消失、另一個只剩一半。以下為既有 [metadata.json](metadata.json) 中的精確簽名，原文僅作詳細數值與容差補充，沒有改寫檔案：

> Default reverse backward silently drops or halves forward-mode tangents; create_graph=True is correct.

## 分類理由與根因證據

backward 因 GradMode 關閉改讀沒有 fw tangent 的 saved LU，破壞混合 AD 的狀態傳遞。

上游內文／討論提供機制分析，未自行修補驗證：backward 因 GradMode 關閉改讀沒有 fw tangent 的 saved LU，破壞混合 AD 的狀態傳遞。

來源：[Issue 內文與討論](https://github.com/pytorch/pytorch/issues/200600)；2026-11-23 已讀 Issue 內文及頁面載入的討論（不代表所有分頁討論）。上游分析與本機的錯誤簽名驗證分開，不將推測視為確定根因。

可見討論定位：[討論 1](https://github.com/pytorch/pytorch/issues/200600#issuecomment-6123290698)。

## Reproducer 說明

[test_bug.py](test_bug.py) 保留原本操作、斷言、輸入、控制組與必要呼叫歷史。入口為 `test_known_bug_signature`。本案檢查的是「一個 tangent 消失、另一個只剩一半」，PASS 表示已知錯誤仍存在，不是一般正確性測試。正確參考及預期為「兩個 tangent 分別 -0.25、0.25」。

從專案根目錄單案執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/training_state/wrong_gradient/torch_200600/test_bug.py
```

## 版本與驗證證據

- 本次實測：PyTorch `2.15.0+cpu`，git `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`。
- Python `3.14.10`、pytest `9.0.1`、`Linux-7.3.5-arch1-1-x86_64-with-glibc2.44`、CPU `AVX512`。
- 原 metadata 環境：`{"torch": "2.15.0+cpu", "python": "3.14.10", "platform": "linux_x86_64", "device": "cpu"}`。
- 原 metadata 紀錄：runs=10、passes=10、review=pending。這是繼承的紀錄，本次未重新完成十次獨立執行。
- 搬移驗證：原始整批 100 passed；暫存新結構整批 100 passed；正式搬移後 100 passed, 7 warnings。每階段一次，沿用 compiler cache，非十次隔離／冷編譯。
- 上游其他版本僅為 [Issue](https://github.com/pytorch/pytorch/issues/200600) 的報告，本次未重測；第一個修復版本：`unknown`。

## 限制與待確認事項

無待決的分類問題；不代表 testcase 已獲人工認證。

只涵蓋目前 test_bug.py 的固定變體；不把 Issue 內所有 API、裝置或 dtype 變體視為已驗證。

本次是分類與搬移相容性工作，未修改或重新認證每個斷言；沒有完成 Mirage 接入。

## 原始資料保存與搬移追蹤

- 原路徑：`bugs/torch_200600/`
- 新路徑：`bugs/training_state/wrong_gradient/torch_200600/`
- 原始必要檔案連同既有附屬檔案整個搬移，沒有複製成第二份 Case。
- test_bug.py SHA-256：`38ddb582800f23035c58b8327147a74c791f8884bf4e3698a536c959d029fee6`
- metadata.json SHA-256：`29ac44a1d747e61fe98e6d4d0f02c158a6552505185d2267e3b019d7999a22c8`（2026-12-28 升級為 Schema v2；v1 為 `e5cb6dd5fc23c8a764297bf79b247dc2e297969e54805437af49633a9b44b976`）
- 核對時 Issue body SHA-256：`b8877240a6bd53c5c296a5330ffb89e4bd6ba88e5b9447bc8a911bb8f46afbe0`（指取得的 Markdown 內文，不是整個 HTML）。
- 完整備份、還原程序及批次驗證見[總目錄](../../../README.md)。
