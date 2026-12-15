# 設計說明 05：單目初始化

狀態：已實作（階段 3）
依據：下列公開文獻；未參考任何 GPL 專案原始碼。

## 目標

單目相機一開始沒有地圖，也沒有尺度。初始化要從兩幀之間的特徵對應中：

1. 判斷場景是「一般三維結構」還是「平面 / 純旋轉」，選擇合適的兩視圖模型；
2. 解出第二幀相對第一幀的旋轉 R 與平移方向 t；
3. 三角化出第一批地圖點，作為階段 4 PnP 追蹤的起點。

失敗時要能說清楚原因（移動不夠、視差不足、解有歧義），並在之後的幀繼續嘗試，
而不是產生一張錯的地圖。

## 輸入與輸出

輸入：前端（設計說明 04）輸出的 `TrackedFrame`，需要相機模型（正規化座標）。

```
struct Correspondence { int64_t id; Vec2 ref; Vec2 cur; };   // 正規化座標
InitializationResult initializeTwoView(correspondences, focal_px, config);

class MonocularInitializer {
  // 每幀呼叫；成功時回傳結果，之後的幀交給階段 4。
  std::optional<InitializationResult> addFrame(const TrackedFrame&);
};
```

`InitializationResult`：
- `T_cur_ref`：目前幀相對參考幀的位姿（參考幀為世界座標原點）。
- `landmarks`：`{track id, 參考幀座標系下的 3D 點}`。
- 尺度正規化：地圖點深度的中位數 = 1。單目的絕對尺度未知，之後由 RGB-D / IMU 提供。
- 診斷：選到的模型、兩個模型的 GRIC 分數、內點數、三角化點數、視差中位數、失敗原因。

## 參考幀策略（MonocularInitializer）

1. 第一個特徵數 ≥ `min_features` 的幀設為參考幀。
2. 之後每一幀取出與參考幀相同 ID 的追蹤點。共同點數 < `min_features`，或少於參考幀的
   `min_track_ratio`，代表參考幀已經太舊，改用目前幀當新的參考幀。
3. 共同點的像素位移中位數 < `min_disparity_px`（預設 30 px）時不嘗試，等相機移動更多。
4. 否則執行兩視圖初始化；失敗就保留參考幀，下一幀再試。

## 兩視圖初始化

### 1. 同時估計兩個模型
- **本質矩陣 E**：Nistér 五點法 + 穩健估計（正規化座標）。描述一般三維場景的相對運動。
- **單應矩陣 H**：DLT + 穩健估計（正規化座標）。描述平面場景，或平移相對深度可忽略的運動（含純旋轉）。
- 兩者都用 OpenCV 的 `USAC_ACCURATE`（RANSAC + 局部最佳化 + 對全部內點做最終精修）。
  一般的 RANSAC 只回傳最小樣本解；實測在 0.5 px 雜訊下，旋轉誤差 0.40°、平移方向誤差 3.7°，
  改用 USAC_ACCURATE 後降到 0.19° / 1.6° 以下（20 組隨機場景中的最差值）。

### 2. 用 GRIC 選模型
Torr 的 Geometric Robust Information Criterion，在「殘差」與「模型複雜度」之間取捨，
分數低者勝出：

```
GRIC = Σ ρ(e_i² / σ²) + λ1·d·n + λ2·k
ρ(x) = min(x, λ3·(r − d))
r = 4（兩張影像的座標維度），λ1 = ln r，λ2 = ln(r·n)，λ3 = 2
H：d = 2，k = 8　　E：d = 3，k = 5
```

- e：E 用 Sampson 距離，H 用雙向轉移誤差的平均；都換算成像素（乘上 fx）。
  嚴格說，GRIC 要的是 4D 幾何誤差：H 的轉移誤差含兩張影像的雜訊，約是它的 2 倍，所以 H 被多罰，
  雜訊接近 σ 的平面會選到 E。改成一半的版本在 TUM fr1 上初始化更晚、精度更差，**不採用**
  （`docs/validation/2026-12-15_mono_initializer.md`）。
- σ：特徵定位誤差，預設 1 px。
- ρ 有上限，所以外點不會主導分數。

選 GRIC 而不是單純比內點數：H 的自由度較低，在平面或低視差場景下即使 E 也能擬合，
GRIC 會正確偏好 H；一般場景下 H 的殘差會變大，E 勝出。

### 3. 位姿假設與三角化檢驗
- E 分解出 4 組 (R, t)；H 分解（Malis & Vargas）出最多 4 組 (R, t, n)。
- 每組假設都用同一套檢驗：對 **E 與 H 內點的聯集**做線性三角化（DLT，Hartley & Zisserman 12.2）。
  用聯集而不只用所選模型的內點，是因為 H 分解出的兩組可行解對平面上的點解釋得一樣好，
  只有不在主平面上的點（E 的內點、H 的外點）能分辨它們（TUM 驗證中發現，見
  `docs/validation/2026-10-27_tum_fr1_xyz.md`）。
  只接受同時滿足下列條件的點：
  - 兩個視圖中深度皆 > 0；
  - 兩個視圖的重投影誤差 < `max_reprojection_px`；
  - 兩條視線夾角 ≥ `min_point_parallax_deg`（太小的點深度不可信）。
- 合格點數最多的假設勝出。若第二名的合格點數 > 最佳的 `max_ambiguity_ratio`（預設 0.7），
  判定為歧義（常見於低視差的平面場景），本次放棄。

### 4. 接受條件
- 合格點數 ≥ `min_triangulated`（預設 50）。
- 合格點的視差角中位數 ≥ `min_median_parallax_deg`（預設 2.5°）。

純旋轉的判定不依賴三角化：用最佳假設的 R 把目前幀的視線轉回參考幀，計算與參考幀視線的
夾角中位數（「扣除旋轉後的視差」）。純旋轉時這個值 ≈ 0，合格點也不足，以「視差不足」失敗。
這個值只用來**命名**失敗原因（合格點不足或歧義時，若它 < `min_median_parallax_deg` 就回報視差不足），
不單獨拒絕：它包含遠處、視差很小的點（逐點檢查本來就會排除），2026-12-15 之前把它當成門檻時，
「遠處背景佔多數、近處點足夠」的場景會被拒絕。
這正是期望的行為：純旋轉無法建立有深度的地圖。三角化在兩條視線重合時本來就沒有唯一解
（DLT 的零空間變成二維），`triangulateDlt` 也會偵測這種情況並回報失敗。

平面場景的單應矩陣分解，在可見性約束之後一般仍有兩組物理上可行的解（Malis & Vargas）。
若兩者的合格點數接近，會以「歧義」失敗，等待更大的運動再試。

## 參數（`InitializerConfig`）

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| min_features | 100 | 參考幀與共同點的最少數量 |
| min_track_ratio | 0.5 | 共同點 / 參考幀特徵數低於此值就換參考幀 |
| min_disparity_px | 30 | 位移中位數低於此值就不嘗試（TUM 驗證後由 20 調整） |
| sigma_px | 1.0 | GRIC 的量測誤差（RANSAC 用 `ransac_threshold_px`） |
| ransac_threshold_px | 2.0 | E、H 的 RANSAC 門檻 |
| max_reprojection_px | 2.0 | 三角化點的重投影誤差上限 |
| min_point_parallax_deg | 0.5 | 單點視差角下限 |
| min_median_parallax_deg | 2.5 | 合格點視差角中位數下限（TUM 驗證後由 1.5 調整） |
| min_triangulated | 50 | 合格點數下限 |
| max_ambiguity_ratio | 0.7 | 第二名 / 最佳合格點數的上限 |

## 量測結果（階段 3 完成時）

合成場景，f = 500，640×480 視野，0.5 px 雜訊，10% 外點，20 組隨機場景：

| 指標 | 最差值 |
| --- | --- |
| 旋轉誤差 | 0.19° |
| 平移方向誤差 | 1.58° |
| 結構誤差（扣除尺度後的中位數） | 1.43% |
| 每次嘗試耗時（i5-8300H） | 平均 16 ms |

初始化期間「前端 + 初始化」會超過 20 ms 的每幀預算。這只發生在尚未初始化、且位移已達門檻
的幾幀；若需要，可改成每 N 幀嘗試一次，或移到背景執行緒（階段 6）。

## 已知限制

- 初始地圖只做線性三角化，沒有兩視圖 BA；階段 5 加入 Ceres 之後補上。
- 魚眼超過 90° 的點沒有正規化座標，前端已排除。

## 驗證

合成場景單元測試（已知真值）：
- DLT 三角化在無雜訊時精確還原；
- 一般三維場景 GRIC 選 E，平面場景選 H；
- 一般場景加 0.5 px 雜訊與 10% 外點時，R 誤差 < 0.2°、t 方向誤差 < 2°，
  對齊尺度後的地圖點誤差小；
- 平面場景經由 H 成功初始化；
- 純旋轉以「視差不足」失敗；
- 初始化器的參考幀切換與位移門檻邏輯。

`anchora_track --init` 在真實影像上視覺化初始化結果，並可輸出 PLY 點雲檢查形狀。

## 參考文獻

- Longuet-Higgins, "A Computer Algorithm for Reconstructing a Scene from Two Projections", Nature 1981。
- Nistér, "An Efficient Solution to the Five-Point Relative Pose Problem", TPAMI 2004。
- Torr, "Geometric Motion Segmentation and Model Selection", Phil. Trans. Royal Society A, 1998。
- Torr, Fitzgibbon & Zisserman, "The Problem of Degeneracy in Structure and Motion Recovery from
  Uncalibrated Image Sequences", IJCV 1999。
- Malis & Vargas, "Deeper Understanding of the Homography Decomposition for Vision-Based Control", INRIA RR-6303, 2007。
- Hartley & Zisserman《Multiple View Geometry》第 4 章（DLT）、第 9 章（E 分解）、第 11 章（Sampson 誤差）、第 12 章（三角化）。
