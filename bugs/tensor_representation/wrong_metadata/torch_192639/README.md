# #192639：tensor 包裝後，`unpack_dual` 看不到 tangent

[GitHub issue](https://github.com/pytorch/pytorch/issues/192639) · [同類案例](../README.md) · [專案首頁](../../../../README.md)

## 這個 bug 是什麼

Dual tensor 是 forward-mode 自動微分用的 tensor，除了原本的數值，還帶著一份 tangent（方向導數）。

把 dual tensor 傳進 `dispatch_functionalize` 包裝過的函式後，`unpack_dual` 會說它沒有 tangent，而且不會報錯。

| 執行方式 | `unpack_dual(t).tangent is not None` |
| --- | --- |
| 直接執行 | `True`（正確） |
| 經過 `dispatch_functionalize` | `False`（應為 `True`） |

## 可能的原因

`dispatch_functionalize` 會在 tensor 外面包一層 `FunctionalTensor`。`unpack_dual` 可能只讀了外層，而 tangent 在內層，所以找不到。

這是 issue 回報者的推測，PyTorch 維護者尚未確認。

## 分類

- 原因：`tensor_representation`
- 症狀：`wrong_metadata`。數值沒有錯，錯的是 tensor 附帶的 tangent 資訊。

## 測試怎麼判斷

[test_bug.py](test_bug.py) 先確認直接執行時看得到 tangent，再確認包裝後看不到。**測試通過代表 bug 還在。**

```bash
./run.sh one 192639
```

## 注意

- 不要和 [#192629](https://github.com/pytorch/pytorch/issues/192629) 搞混。兩者症狀相同，但 #192629 走的是 `torch.func.functionalize`（C++ 路徑）。
- 復現次數已歸零，等待重新執行。目前次數見 [metadata.json](metadata.json)。
