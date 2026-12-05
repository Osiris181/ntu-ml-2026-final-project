# 導讀

這份文件給「沒讀過程式碼」的人看，包含我自己和組員。更新日期：2026-11-15。
所有路徑都從專案根目錄算起。英文的完整紀錄在各資料夾的 `README.md`。

## 1. 一分鐘版本

- **任務：** 每天預測 50 檔台股「收盤會不會高於開盤」，填 1（會）或 0（不會）。
- **我的方法：** Random Forest（隨機森林），是很多棵決策樹一起投票的模型。
- **最後的做法：** 不直接猜漲跌，而是讓模型幫 50 檔股票打分數，每天把分數最高的 25 檔填 1，其餘填 0。
- **成績：** 驗證分數從最初的 0.000329 進步到 0.000812。全部填 0 的分數是 0.000247。
- **現況：** 模型已經凍結（不再改），Phase 2 每天只更新資料、產出預測檔。
- **後來又做了 9 個想改進的實驗，全部沒有比較好**，所以模型沒有再動。這也是一個可以寫進報告的結論。

## 2. 先懂這 7 個詞

| 詞 | 白話意思 |
|---|---|
| 分數（official score） | 猜對方向就賺到當天的漲跌幅，猜錯就賠。全部平均起來。數字很小是正常的，0.0008 代表平均每筆賺 0.08%。 |
| 驗證（CV） | 用過去的資料訓練，拿「下一年」來考試。考三次：2023、2024、2025 年。三年的平均就是驗證分數。 |
| seed | 隨機森林有隨機性，所以每個設定用 5 個不同的亂數種子各跑一次，共 3 年 × 5 = 15 個分數。 |
| F0 | 全組共用的 21 個特徵（模型的輸入），例如昨天的漲跌、成交量、RSI、外資買賣超。定義在 `shared/features.py`。 |
| t−1、t−2 | 預測今天時能用哪一天的資料。價格和技術指標用昨天（t−1）；三大法人資料用前天（t−2），因為全組約定比較保守。 |
| `top_half` | 我的決策規則：每天 50 檔中分數最高的 25 檔填 1。好處是大盤一起漲或一起跌的部分會互相抵銷，模型只需要排出「誰比較強」。 |
| Keep / Drop | 每個實驗事先定好的判定：平均更高、15 次比較至少贏 10 次、沒有任何一年明顯變差，才保留（Keep）；否則放棄（Drop）。 |

## 3. 我做了什麼（依時間順序）

### 第一段：找到模型（E1–E7）

| 實驗 | 做了什麼 | 驗證分數 | 資料夾 |
|---|---|---:|---|
| E1 | 全組規定的基準版：隨機森林直接猜漲跌 | 0.000329 | `members/jianxuan/e1/` |
| E2 | 調參數；改成「預測漲跌幅」而不是「猜漲跌」 | 0.000583 | `members/jianxuan/e2/` |
| E3 | 加 K 線型態特徵；改成預測「比當天平均強多少」（α） | 0.000781 | `members/jianxuan/e3/` |
| E4 | 採用 `top_half` 規則 | **0.000785 / 0.000812** | `members/jianxuan/e4/` |
| E5 | 加產業別 | 沒有幫助 | `members/jianxuan/e5/` |
| E6 | 加美股類股 | 沒有幫助 | `members/jianxuan/e6/` |
| E7 | 近期資料加重 | 變差 | `members/jianxuan/e7/` |

最大的兩次進步是「猜漲跌 → 預測漲跌幅」和「每天選前一半」。

### 第二段：把最好的模型整理成可交付的版本

- 位置：`members/jianxuan/final/`
- 有兩個版本，都保留：

| | regressor 版 | α 版 |
|---|---|---|
| 程式裡的名字 | `regressor__top_half` | `alpha__top_half` |
| 驗證分數 | 0.000785 | 0.000812 |
| 輸入 | 只用全組的 21 個 F0 特徵 | F0 去掉美股和大盤等 5 個，再加 15 個自製特徵 |
| 預測目標 | 當天的漲跌幅 | 比當天全體平均強多少 |
| 優點 | 簡單，符合全組「只用 F0」的約定 | 分數最高 |

- 兩者的差距在雜訊範圍內（15 次比較只贏 7 次），所以不能說 α 版一定比較好。

### 第三段：五階段的改進計畫（Stage 0–4）

| 階段 | 做了什麼 | 結果 | 資料夾 |
|---|---|---|---|
| 0 | 不訓練，只做檢查：有沒有偷看未來、資料乾不乾淨、模型錯在哪 | 完成 | `members/jianxuan/stage0/` |
| 1-0 | 修掉更新資料裡「整天都是 −1」的髒資料 | 完成（修 bug） | `members/jianxuan/stage1/` |
| 1-1 | 預測目標改成「漲跌幅 ÷ 波動」 | Drop | `members/jianxuan/stage1/` |
| 2-1 | 依重要性砍掉沒用的特徵 | Drop | `members/jianxuan/stage2/` |
| 2-2 | 砍掉重複的特徵 | Drop | `members/jianxuan/stage2/` |
| 3-1 | 加法人 5 日累計買賣超 | Drop | `members/jianxuan/stage3/` |
| 3-2 | 加 4 個風險特徵（beta、個股波動等） | Drop | `members/jianxuan/stage3/` |
| 4-1 | 兩個版本的排名平均 | Drop | `members/jianxuan/stage4/` |
| 4-2 | 換成線性模型 Ridge | Drop（0.000609） | `members/jianxuan/stage4/` |
| 4-3 | 隨機森林 + Ridge 排名平均 | Drop | `members/jianxuan/stage4/` |

### 第四段：Phase 2 第一天

- 2026-11-15 從課程資料服務下載了到 11/13 的資料，放在 `data_11_13/`。
- 用凍結的模型產出 11/16 的預測檔，放在 `submissions/`。

## 4. 要跟組員講的 5 個重點

1. **模型賺的分數大半來自「買波動小的股票、放空波動大的股票」。** 不用任何機器學習，只把每天波動最低的 25 檔填 1，就有 0.000627 分。模型真正的選股能力大約只占一半。
2. **模型怕「活潑的股票領漲」的日子。** 大盤跌的日子它賺，大盤漲的日子它賠。最慘的 100 筆有 94 筆是「填 0 結果大漲」。
3. **美股資料的日期有問題。** 原始資料裡，F0 用到的美股比實際可用的晚一天；9 月以後的更新資料日期標法又不一樣。這不是偷看未來，但訓練和實戰不一致。細節在 `members/jianxuan/stage0/README.md`。這會影響所有用到美股特徵的組員。
4. **更新資料裡有「整天都是 −1」的日子**（9/25、9/28、10/9、10/23、10/26，看起來是休市日）。共用的 `shared/updated_features.py` 會把它們當成真的交易日，算出來的特徵會錯大約 20 個交易日。我只在自己的流程裡修掉了，共用程式沒有動。
5. **外資買賣超用昨天（t−1）的訊號穩定，用前天（t−2）的訊號在 2023 年後消失了。** 全組現在鎖定用 t−2。要不要改需要大家討論，並確認證交所的公布時間。

## 5. 從哪裡看起

建議的閱讀順序：

1. **這份文件**：`members/jianxuan/GUIDE_zh.md`
2. **總覽（英文）**：`members/jianxuan/README.md`
3. **最終模型的說明**：`members/jianxuan/final/README.md`
4. **模型錯在哪**：`members/jianxuan/stage0/README.md`
5. 想看某個實驗的細節，再看該資料夾的 `README.md`

### `members/jianxuan/final/` 裡的程式

| 檔案 | 做什麼 |
|---|---|
| `features.py` | 做出 α 版需要的 15 個額外特徵；清掉 −1 髒資料 |
| `model.py` | 兩個模型的設定、訓練方式、`top_half` 規則 |
| `cv.py` | 重跑驗證，確認分數可以重現 |
| `save_model.py` | 用 2020–2025 年全部資料訓練一次，把模型存起來 |
| `predict.py` | 讀取存好的模型，產出預測檔。不會重新訓練 |
| `holdout.py` | 一次性的期末考（2026 年 1–5 月）。**還沒跑** |

### 數據放在哪

- 每個實驗的數字：`results/jianxuan_*/`
- 存好的模型：`results/jianxuan_rf_final_artifact_v3/`
- 預測檔：`submissions/`

注意：`results/` 和 `submissions/` 不會上傳到 GitHub（被 `.gitignore` 排除）。組員要自己重跑才會有。

## 6. 現在處於哪個階段

- **模型：** 已凍結。Phase 2 期間不能重新訓練，這是全組約定。
- **Phase 1：** 已上傳過，全組排行榜分數 0.001487。
- **Phase 2：** 11/16 開始，每天 09:00 前上傳。11/16 的檔案已做好。
- **還沒做、需要決定的事：**

| 事項 | 誰決定 |
|---|---|
| Phase 2 要交 α 版還是 regressor 版 | 我和組員。α 版用了 F0 以外的特徵，協議要求先講好 |
| 跑一次性的期末考驗證 | 全組同意「不再改」之後才跑，只能跑一次 |
| 美股日期要用哪一種標法 | 全組 |
| 法人資料要不要改用 t−1 | 全組 |
| `data_11_13/` 要不要放上 GitHub | 全組 |

## 7. Phase 2 每天要做的事

1. 從課程資料服務下載最新資料，放進新資料夾，例如 `data_11_16/`。
2. 從比賽網站下載當天的範本。
3. 在專案根目錄執行（日期和資料夾名稱換成當天的）：

```text
uv run python -m members.jianxuan.final.predict --config alpha__top_half --template <當天範本的路徑> --update-dir data_11_16 --output submissions/jianxuan_rf_final_alpha_2026-11-17.csv
```

4. 把產出的檔案上傳到比賽網站，並在 Submission Status 確認。

- 要交 regressor 版就把 `alpha__top_half` 換成 `regressor__top_half`。
- 沒上傳的那天，系統會自動全填 0。
- 資料服務的存取金鑰不要寫進任何檔案，也不要放上 GitHub。

## 8. 上傳到 GitHub 要注意的事

### 我改到的共用檔案

| 檔案 | 改了什麼 | 對組員的影響 |
|---|---|---|
| `pyproject.toml` | 加了一行 `scikit-learn>=1.5,<2` | 組員拉下來後要執行 `uv sync` |
| `uv.lock` | 套件版本鎖定檔，跟著上面那行更新 | 最容易發生合併衝突的檔案 |
| `.gitignore` | 加了 `.DS_Store` | 沒有影響 |

其餘的改動都在 `members/jianxuan/` 和 `tests/test_jianxuan_*.py`，不會和組員衝突。

### 不要上傳的東西

| 路徑 | 原因 |
|---|---|
| `ntu_ml_resource/` | 78 MB 的課程教材 |
| `final.pdf`、`Financial_Prediction_with_SDAI_Motivation.pdf` | 個人檔案；`final.pdf` 和已有的 `final_project.pdf` 重複 |
| `.agents/` | 個人工具設定 |
| `CLAUDE.md` | 個人工具設定，要不要放由全組決定 |
| `data_11_13/` | 先問組員。之前的 `updated_data_7_Nov/` 有放上去，所以可能可以，但要大家同意 |

**絕對不要用 `git add -A` 或 `git add .`**，會把上面這些全部加進去。

### 建議的步驟

在專案根目錄依序執行：

```text
git switch -c jianxuan/rf-final
git add .gitignore pyproject.toml uv.lock members/jianxuan tests/test_jianxuan_e2.py tests/test_jianxuan_e3.py tests/test_jianxuan_e4.py tests/test_jianxuan_e5.py tests/test_jianxuan_e6.py tests/test_jianxuan_e7.py tests/test_jianxuan_final.py tests/test_jianxuan_stage3.py
git status
git commit -m "Add jianxuan Random Forest experiments, frozen final models and stage 0-4 studies"
git fetch origin
git merge origin/main
uv run python -m unittest tests.test_shared tests.test_updated_features tests.test_jianxuan_final tests.test_jianxuan_stage3
git push -u origin jianxuan/rf-final
```

每一步的意思：

1. `git switch -c ...`：開一個自己的分支，不直接改 `main`。
2. `git add ...`：只挑要上傳的檔案。
3. `git status`：檢查一次，確認綠色的清單裡沒有上面「不要上傳」的東西。
4. `git commit`：存檔。
5. `git fetch` 加 `git merge origin/main`：把組員最新的東西合併進來。
6. `uv run python -m unittest ...`：跑測試，確認合併後沒壞。
7. `git push`：上傳。之後到 GitHub 網頁開一個 Pull Request，請組員看過再合併進 `main`。

### 如果合併時出現衝突

- **`uv.lock` 衝突：** 不要手動改。執行下面三行，讓工具重新產生：

```text
git checkout --theirs uv.lock
uv lock
git add uv.lock
```

- **`pyproject.toml` 衝突：** 打開檔案，把兩邊新增的套件都留下來，刪掉 `<<<<<<<`、`=======`、`>>>>>>>` 這三種標記行。然後執行 `uv lock`，再 `git add pyproject.toml uv.lock`。
- 解完衝突後執行 `git commit`，再跑一次測試。
- 不確定的時候先停下來問，不要用 `git push --force`。

### 上傳後要通知組員

1. 拉下來後執行 `uv sync`（因為多了 scikit-learn）。
2. `results/` 不在 GitHub 上，想看數字要自己重跑，指令在各資料夾的 `README.md`。
3. 第 4 節的 5 個重點，特別是美股日期和 −1 髒資料，會影響到他們的模型。
4. `tests/test_zhenci_e12*` 在我的電腦上因為沒裝 `torch` 而失敗，這是原本就有的狀況，不是我造成的。

## 9. 組員可能會問的問題

**問：為什麼分數這麼小？**
答：分數是「平均每筆預測賺到的漲跌幅」。台股一天的日內漲跌平均接近 0，所以 0.0008 已經是全部填 0 的三倍多。

**問：`top_half` 是不是看了驗證結果才想到的？**
答：是。它是在 E3 的驗證結果裡注意到的，E4 才正式採用。所以驗證分數可能偏樂觀，只有還沒跑的期末考驗證是完全獨立的。

**問：做了 9 個實驗都失敗，是不是白做？**
答：不是。每個實驗都事先定好判定規則，結果一致指向同一個結論：在現有資料和 t−2 規則下，隨機森林已經到頂。報告要求比較多種做法並說明原因，這些都是材料。

**問：有沒有偷看未來的資料？**
答：Stage 0 重新檢查過。21 個 F0 特徵和原始資料重算的結果完全一致，新加的特徵都有測試確認「改動當天的資料不會影響當天的特徵」。但是資料的實際公布時間沒有外部證明，這是全組共同的未解問題。

**問：α 版和 regressor 版該交哪一個？**
答：兩者差距在雜訊範圍內。α 版平均高一點但各年起伏大；regressor 版簡單、只用 F0。要保守就交 regressor 版。
