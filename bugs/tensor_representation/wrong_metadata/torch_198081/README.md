# PyTorch Issue #198081

上游標題：[inductor] `torch.any` on a uint8 tensor returns bool under `torch.compile` (eager and `torch.all` keep uint8), so downstream uint8 arithmetic silently changes

[GitHub Issue](https://github.com/pytorch/pytorch/issues/198081) · [分類目錄](../README.md) · [總目錄](../../../README.md)

## 分類與主要 API

- Primary Cause：`tensor_representation`
- Secondary Cause：`無`
- Primary Observation：`wrong_metadata`
- Secondary Observations：`wrong_forward_value`
- Classification Confidence：`high`（只指分類）
- 原始 metadata 分類：`tensor_metadata`；保留原文，不覆寫。

| API | 在本案的作用 |
| --- | --- |
| `torch.any` | 主要受測 API |
| `torch.compile` | 觸發編譯／快取路徑的必要入口 |

## 觸發條件

uint8 reduction 後再做整數算術。

## 正確行為與實際行為

**Expected Behavior：** 輸出 dtype 為 uint8 並保留 wraparound 語意。

**Actual Behavior：** 變成 bool，後續計算變為 int64 的 300。

## 錯誤簽名（Bug Signature）

變成 bool，後續計算變為 int64 的 300。以下為既有 [metadata.json](metadata.json) 中的精確簽名，原文僅作詳細數值與容差補充，沒有改寫檔案：

> Compiled reduction returns bool and subsequent arithmetic changes from uint8 wraparound to int64 300.

## 分類理由與根因證據

reduction 把輸入轉 bool 後沒有回復 uint8 輸出表示。

上游內文／討論提供機制分析，未自行修補驗證：reduction 把輸入轉 bool 後沒有回復 uint8 輸出表示。

來源：[Issue 內文與討論](https://github.com/pytorch/pytorch/issues/198081)；2026-11-23 已讀 Issue 內文及頁面載入的討論（不代表所有分頁討論）。上游分析與本機的錯誤簽名驗證分開，不將推測視為確定根因。

可見討論定位：[討論 1](https://github.com/pytorch/pytorch/issues/198081#issuecomment-5778159465)。

## Reproducer 說明

[test_bug.py](test_bug.py) 保留原本操作、斷言、輸入、控制組與必要呼叫歷史。入口為 `test_known_bug_signature`。本案檢查的是「變成 bool，後續計算變為 int64 的 300」，PASS 表示已知錯誤仍存在，不是一般正確性測試。正確參考及預期為「輸出 dtype 為 uint8 並保留 wraparound 語意」。

從專案根目錄單案執行：

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib bugs/tensor_representation/wrong_metadata/torch_198081/test_bug.py
```

## 版本與驗證證據

- 本次實測：PyTorch `2.15.0+cpu`，git `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e`。
- Python `3.14.10`、pytest `9.0.1`、`Linux-7.3.5-arch1-1-x86_64-with-glibc2.44`、CPU `AVX512`。
- 原 metadata 環境：`{"torch": "2.15.0+cpu", "python": "3.14.10", "platform": "linux_x86_64", "device": "cpu"}`。
- 原 metadata 紀錄：runs=10、passes=10、review=pending。這是繼承的紀錄，本次未重新完成十次獨立執行。
- 搬移驗證：原始整批 100 passed；暫存新結構整批 100 passed；正式搬移後 100 passed, 7 warnings。每階段一次，沿用 compiler cache，非十次隔離／冷編譯。
- 上游其他版本僅為 [Issue](https://github.com/pytorch/pytorch/issues/198081) 的報告，本次未重測；第一個修復版本：`unknown`。

## 限制與待確認事項

無待決的分類問題；不代表 testcase 已獲人工認證。

只涵蓋目前 test_bug.py 的固定變體；不把 Issue 內所有 API、裝置或 dtype 變體視為已驗證。

本次是分類與搬移相容性工作，未修改或重新認證每個斷言；沒有完成 Mirage 接入。

## 原始資料保存與搬移追蹤

- 原路徑：`bugs/torch_198081/`
- 新路徑：`bugs/tensor_representation/wrong_metadata/torch_198081/`
- 原始必要檔案連同既有附屬檔案整個搬移，沒有複製成第二份 Case。
- test_bug.py SHA-256：`e1ae877bfe150f6e966c5b480a393889003185a89870f009e516f93536f84d0b`
- metadata.json SHA-256：`b8ab24f7289da2e83c6175c842a17bf40f7dfae785e47ea7ee2b55de261c0002`（2026-12-28 升級為 Schema v2；v1 為 `5619ccc6947c9e1a1b18411e1475bb570e6288d627457c47a603d0786d4dcc62`）
- 核對時 Issue body SHA-256：`1c9bc380fec34f0021aa35f00413d91770d7e118374253cbcdae6518cc6c727c`（指取得的 Markdown 內文，不是整個 HTML）。
- 完整備份、還原程序及批次驗證見[總目錄](../../../README.md)。
