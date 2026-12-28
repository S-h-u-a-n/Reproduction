# PyTorch Issue #192639

上游標題：`dispatch_functionalize` hides forward-mode tangents from `unpack_dual` (Python FunctionalTensor path)

[GitHub Issue](https://github.com/pytorch/pytorch/issues/192639) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Primary Cause：`tensor_representation`
- Secondary Cause：`無`
- Primary Observation：`wrong_metadata`
- Secondary Observations：`無`
- Classification Confidence：`high`（只指分類）
- 原始 metadata 分類：`autograd`；保留原文，不覆寫。

| API | 在本案的作用 |
| --- | --- |
| `torch.autograd.forward_ad.unpack_dual` | 主要受測 API |
| `torch._subclasses.functional_tensor.dispatch_functionalize` | 共同觸發、狀態／表示操作或參考 API；範圍限於本案測試 |

## 觸發條件

dual tensor 經 dispatch_functionalize 包裝。

## 正確行為與實際行為

**Expected Behavior：** unpack_dual 應保留原 tangent。

**Actual Behavior：** tangent 變成 None。

## 錯誤簽名（Bug Signature）

tangent 變成 None。以下為既有 [metadata.json](metadata.json) 中的精確簽名，原文僅作詳細數值與容差補充，沒有改寫檔案：

> dispatch_functionalize hides a present forward-mode tangent from unpack_dual.

## 分類理由與根因證據

Issue 指出 wrapper 的 _fw_grad 讀取沒有轉向底層 dual tensor；主要是 tensor 包裝表示遺失。

上游內文／討論提供機制分析，未自行修補驗證：Issue 指出 wrapper 的 _fw_grad 讀取沒有轉向底層 dual tensor；主要是 tensor 包裝表示遺失。

來源：[Issue 內文與討論](https://github.com/pytorch/pytorch/issues/192639)；2026-11-23 已讀 Issue 內文及頁面載入的討論（不代表所有分頁討論）。上游分析與本機的錯誤簽名驗證分開，不將推測視為確定根因。

## Reproducer 說明

[test_bug.py](test_bug.py) 保留原本操作、斷言、輸入、控制組與必要呼叫歷史。入口為 `test_known_bug_signature`。本案檢查的是「tangent 變成 None」，PASS 表示已知錯誤仍存在，不是一般正確性測試。正確參考及預期為「unpack_dual 應保留原 tangent」。

從專案根目錄單案執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/tensor_representation/wrong_metadata/torch_192639/test_bug.py
```

## 版本與驗證證據

- 本次實測：PyTorch `2.15.0+cpu`，git `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`。
- Python `3.14.10`、pytest `9.0.1`、`Linux-7.3.5-arch1-1-x86_64-with-glibc2.44`、CPU `AVX512`。
- 原 metadata 環境：`{"torch": "2.15.0+cpu", "python": "3.14.10", "platform": "linux_x86_64", "device": "cpu"}`。
- 原 metadata 紀錄：runs=10、passes=10、review=pending。這是繼承的紀錄，本次未重新完成十次獨立執行。
- 搬移驗證：原始整批 100 passed；暫存新結構整批 100 passed；正式搬移後 100 passed, 7 warnings。每階段一次，沿用 compiler cache，非十次隔離／冷編譯。
- 上游其他版本僅為 [Issue](https://github.com/pytorch/pytorch/issues/192639) 的報告，本次未重測；第一個修復版本：`unknown`。

## 限制與待確認事項

無待決的分類問題；不代表 testcase 已獲人工認證。

只涵蓋目前 test_bug.py 的固定變體；不把 Issue 內所有 API、裝置或 dtype 變體視為已驗證。

本次是分類與搬移相容性工作，未修改或重新認證每個斷言；沒有完成 Mirage 接入。

## 原始資料保存與搬移追蹤

- 原路徑：`bugs/torch_192639/`
- 新路徑：`bugs/tensor_representation/wrong_metadata/torch_192639/`
- 原始必要檔案連同既有附屬檔案整個搬移，沒有複製成第二份 Case。
- test_bug.py SHA-256：`0f44d55352f3ed03d71788fc786b56c4def3c359b98e662b404ccd2cc333f240`
- metadata.json SHA-256：`32f609932621faa032264c46a563d381f18e146468231c85644b35e2b8fa4ff3`（2026-12-28 升級為 Schema v2；v1 為 `95f5b00ad0ec44cc156d5511e3ad248cc68f6eb7cd4b3d4337b1f478908386c4`）
- 核對時 Issue body SHA-256：`e36a3ed3fa03652959d6bd402af8d8dba97a4e320f29220d0683ac51b210d49b`（指取得的 Markdown 內文，不是整個 HTML）。
- 完整備份、還原程序及批次驗證見[總目錄](../../../README.md)。
