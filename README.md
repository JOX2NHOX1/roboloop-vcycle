# RoboLoop V-Cycle

**組立ロボットのAIが失敗する条件を見つけ、勾配学習なしで直す。**

![フレームワーク：定義、生成、実行、判定、修正（WSP）、再試験](docs/images/framework.png)

- **見つける**：自動運転のVモデルと6層ODDを組立作業に応用し、12項目を1つずつ合否判定する。AIが提案した複合シナリオ8種も [Scenic](https://scenic-lang.org/) で試す。
- **直す**：WSP（Weight-Space Programming）で、重みの **1.05%** だけを計算で書き換える。
- **確かめる**：新しい乱数で全項目を試験し直す。

対象：robosuite `NutAssemblySquare`（シミュレーション）、公開済み [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)

## 結果

**FAILは4項目から1項目に減り、PASSだった4項目はPASSのまま。**

| 最終試験 | 原版 | WSP後 |
|---|---|---|
| 正常条件の成功 | 53/60 | 52/60 |
| 12項目の PASS / 保留 / FAIL | 4 / 4 / 4 | **7 / 4 / 1** |
| 複合シナリオ8種の PASS / 保留 / FAIL | 0 / 4 / 4 | **2 / 5 / 1** |

| 原版でFAILの条件 | 原版 | WSP後 | 判定 | p値 |
|---|---|---|---|---|
| 手首画像の輝度 ×0.6 | 7/20 | **18/20** | FAIL → **PASS** | 0.002 |
| 照明 ×0.4 | 11/20 | **35/40** | FAIL → **PASS** | 0.052 |
| 隣の丸ナットまで 130 mm | 9/20 | **28/40** | FAIL → 保留 | 0.16 |
| 作業台の表面輝度 ×0.5 | 0/20 | **12/20** | FAIL → FAIL | 0.0001 |

*p値は改善の片側検定（Holm補正）。4条件をまとめると p = 0.0004。*

![上が原版、下がWSP後（編集A）。初期状態と乱数は共通](docs/images/compare.png)

*上：原版、下：WSP後。開発試験の試行5（0始まり）で、初期状態と乱数は共通。10試行のうち、成功に変わった条件が最も多い例。* [全条件の図](docs/images/results.png)

## WSP

1. 正常な動作を、暗い照明などの別の見た目で描き直す。
2. どの見た目でも正常時に近い特徴が出る重みを、最小二乗で求める。
3. 画像エンコーダの 2,920,448 個を書き換える。勾配学習はしない。

編集案はAI（Codex `gpt-6.3-astra`）が作成。同じ大きさの無作為な書き換えでは改善しなかった（開発40試行の成功：原版15、無作為14、WSP 27）。

## 再現

Ubuntu 22.04（x86-64）、gcc、cmake、NVIDIA GPU（24 GB）、空きメモリ 32 GiB、ディスク約45 GB、[uv](https://docs.astral.sh/uv/)。

**準備**

```bash
export ROBOLOOP_STORE=/path/to/store      # モデルと記録の置き場所（リポジトリの外）
mkdir -p $ROBOLOOP_STORE/odd_runs $ROBOLOOP_STORE/wsp/runs $ROBOLOOP_STORE/wsp/ckpt work
bash env/setup.sh $ROBOLOOP_STORE/vcycle  # 最後に表示される curl でモデル（4.6 GB）を取得
source $ROBOLOOP_STORE/vcycle/activate.sh
CKPT=$ROBOLOOP_STORE/vcycle/ckpt/latest.ckpt; MAIN=$ROBOLOOP_STORE/odd_runs/main1; W=$ROBOLOOP_STORE/wsp
echo "$(cut -d' ' -f1 env/checkpoint.sha256)  $CKPT" | sha256sum -c      # OK 以外なら使わない
```

**1. 原版の試験**（GPU約1.2時間）

```bash
python -m scenarios.run plan    --run $MAIN --suite scenarios/suite --seed 2026122400 --carry-s 0
python -m scenarios.run lock    --run $MAIN --checkpoint $CKPT
python -m scenarios.run execute --run $MAIN --checkpoint $CKPT --workers 12      # 判定：$MAIN/verdicts.json
```

**2. WSP**

```bash
python -m wsp.pairs $MAIN $W/runs/pairs1 0                       # 同じ動作を別の見た目で描き直す
(cd work && python ../wsp/edit_A.py)                             # 重みを計算（CPU、約1分）
python -m wsp.edit apply work/edit_A.npz $W/ckpt/cand_a.ckpt
```

**3. 編集後の試験**（GPU約1.5時間）

```bash
python -m wsp.campaign dev cand_a candidate $W/ckpt/cand_a.ckpt
for c in random reversed; do                                     # 対照：無作為、符号反転（元の実験では時間の都合で符号反転を省略）
  python -m wsp.edit control work/edit_A.npz $c work/$c.npz && python -m wsp.edit apply work/$c.npz $W/ckpt/$c.ckpt
  python -m wsp.campaign dev ctrl_$c $c $W/ckpt/$c.ckpt
done
python -m wsp.campaign exam exam_a $W/ckpt/cand_a.ckpt && python -m wsp.results exam $W/runs/exam_a
```

| フォルダ | 内容 |
|---|---|
| `config/` | 6層ODD（`odd_nut.yaml`）と実行設定 |
| `scenarios/` | シナリオの生成、適用、実行、判定。`suite/` は使った8種 |
| `vcycle/` | 方策と環境 |
| `wsp/` | 重みの計算（`edit_A.py`）、適用、再試験 |

公開用に整理した版。原版の9試行の成否と、書き換えた重みの全数値が元の記録と一致することを確認した。全試験の通し実行はしていない。

## 限界

シミュレーションの1課題・1方策での結果。実機と安全性は未検証。照明と丸ナットの改善は、試行数が少なく5%水準で有意でない。失敗した条件を選んで直したため、平均への回帰を含みうる。

## ライセンス

MIT（`LICENSE`）。利用した公開物は `THIRD_PARTY_NOTICES.md`。重みは再配布しない。

参考：[Diffusion Policy](https://arxiv.org/abs/2303.04137) ／ [arXiv:2405.05439](https://arxiv.org/abs/2405.05439) ／ [6層モデル](https://arxiv.org/abs/2012.06319) ／ NASA Systems Engineering Handbook
