# scratch：試算のスクリプトと結果

パッケージ（`crackscatter/`）と検証（`validation/`）に入れる前の試算を置く．2026-12-22 に，作業用の一時フォルダから移した．
スクリプトはリポジトリのどこからでも動く（場所はファイルの位置から決める）．計算した応答（`out/*.npz`）は，`.gitignore` の
`*.npz` により git には入らない（`validation/results/envelopes` と同じ扱い）．

長さの単位はクラックの半長，時間の単位は半長 ÷ クラックのない岩石の S波速度．dv/v > 0 は，変化後のほうが速いことを表す．

## dvv：保存済みの波形からの，速度変化と相関の低下の試算

波長と同程度のクラックの群（`validation/results/envelopes` の 6 通りの並び）で，クラックの中身だけを変えた組を比べる．
新しい波の計算はしない．

| ファイル | 内容 |
|---|---|
| `first_look.py` | 帯域ごとのストレッチング（`python3 scratch/dvv/first_look.py couple`） |
| `checks.py` | 符号の確認，理論の速度の周波数依存，円と震源を変えた値，窓ごとの値 |
| `mean_wave.py` | 平均した直達波の着く時刻のずれと，理論の比較 |
| `rates.py` | 相関の低下の速さ |
| `*.log` | それぞれの出力 |

## micro：微小亀裂の群の直接計算（境界積分法）

半径 80 の円内に 2004 本（密度 0.1），帯域の中心 ka = 0.25（S波の波長はクラックの長さの 12.6 倍）．並びは 1 通り．
クラックの中身は，空，ガス入り（ばね C = 1），液体入り（開口しない）．

| ファイル | 内容 |
|---|---|
| `model.py` | 設定と計算（`python3 scratch/micro/model.py 80 3 1`，液体入りは末尾に `liquid`） |
| `analyse2.py` | 平均した直達波の速度と，経過時間の窓ごとのストレッチング（末尾に `dry liquid` で空 → 液体入り） |
| `wavenumbers.py` | 近くの項も入れた式の当てはめによる，周波数ごとの速度 |
| `coherent.py` | 後続波を，震源の対称性を保つ部分と残りに分ける |
| `levels.py`，`floor.py` | 後続波のエネルギーの変化，時間波形に戻すときの誤差の目安 |
| `accuracy.py`，`basis_check.py`，`bench.py` | 展開の項数の影響，エネルギーの釣り合い，計算時間（半径 40 の小さい並び） |
| `analyse.py` | 上のスクリプトが使う関数．`analyse_40.log` は，円を 2 つだけ置いた最初の試算の記録 |
| `out/` | 周波数ごとの応答 |

## mixed：混合モデル

波長と同程度のクラックの群（`validation.envelope_data` の配置 1，空）を，微小亀裂（半長 0.01，密度 0.1）を平均として
含めた母岩（`crackscatter.smear_small_cracks`）の中に置き，微小亀裂の中身を変えた前後を比べる．

微小亀裂の状態は，空（`dry`），ガス入り（`gas`），液体入り（`liquid`），2 割だけガス入り（`gas20`），2 割だけ液体入り
（`liquid20`），空のまま 1 割増（`dry11`）の 6 通り．波長と同程度のクラックは，どの状態でも空のまま変えない．

比べた組は 6 つ．5 つは `dry` からほかの状態への変化で，1 つは `liquid20` → `gas20`（中身の変化で遅くなる組．保存した
応答から解析した）．母岩は，同じ数の微小亀裂なら 空，ガス入り，液体入りの順に速く，どれもクラックのない岩石より遅い．
速くなるか遅くなるかは，どの状態からどの状態へ変わるかで決まる（`states.py` の表）．

| ファイル | 内容 |
|---|---|
| `model.py` | 設定と計算（`python3 scratch/mixed/model.py run 3 dry gas liquid`，確認は `check`） |
| `analyse.py` | 直達波のずれ，窓ごとのストレッチング，理論との比較（`python3 scratch/mixed/analyse.py dry gas`．1 組に 4–5 分） |
| `summary.py` | `analyse.py` の出力の要約（`python3 scratch/mixed/summary.py dry gas dry liquid`） |
| `states.py` | 微小亀裂の状態ごとの母岩の速度と，状態の間の変化，ガス入りのばねの強さ C による違い（理論だけ） |
| `table.py` | 6 つの組の窓ごとの dv/v と相関，理論の値（`python3 scratch/mixed/table.py 3`），相関の低下の速さと係数（`rates`），引き伸ばしによる見かけの相関の低下の確認（`band`） |
| `table.csv`，`table_theory.csv`，`table_rates.csv` | `table.py` の出力．図の材料 |
| `analyse_*.log`，`summary.log`，`states.log`，`table.log`，`table_band.log`，`run*.log`，`check.log` | それぞれの出力 |
| `out/` | 周波数ごとの応答（`validation/results/envelopes` と同じ形式） |

相関の低下は，-ln(相関) = K ω² Δ² t（Δ は P波と S波の走時の変化率の差，t は経過時間）で見積もる．K は P波と S波が
入れ替わる時間から決まり，合わせるパラメータはない（導出は `table.py` の冒頭）．中間と高い帯域では，測った K は見積もりの
0.7–1.0 倍．低い帯域では低下が小さく，引き伸ばしによる見かけの低下（速度が一様に e 変わるだけで約 15 e²）と同じ程度で，
K は決まらない．

## figures.py：まとめの図

`micro` と `mixed` の結果の図を PyGMT で描く（`.venv/bin/python scratch/figures.py`，名前を挙げるとその図だけ）．
新しい波の計算はしない．図は `figures/` に書く．様式は `validation/synthetic_figures.py` に合わせた．

| 図 | 内容 |
|---|---|
| `concept.png` | 計算の考え方（2 つのモデル，変えるもの，経路ごとの P波と S波の割合，波形から読む 2 つの量） |
| `states.png` | 微小亀裂の状態ごとの母岩の速度と，状態の間の変化の向き |
| `model.png` | 計算に使ったクラックの配置，震源，観測点 |
| `micro.png` | 微小亀裂だけの計算の波形と包絡線 |
| `waves.png` | 混合モデルの波形（変化の前後）と包絡線 |
| `dvv.png` | 混合モデルの dv/v（直達波，コーダ，見積もり） |
| `decorrelation.png` | 混合モデルの相関の低下と見積もり |

これらの図と結果は，共有ページ「微小亀裂の変化による速度変化と波形相関の低下：2 次元の直接計算と混合モデル」にまとめた
（2026-12-22）．
