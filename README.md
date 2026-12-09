# 基于梯度提升树的企业信贷风险建模与贷后策略优化

[在线交互看板](https://tianqinzhan-del.github.io/credit-risk-strategy/) · [一页研究摘要](docs/summary.pdf) · [SQL](sql/) · [Python](src/) · [下载完整项目](https://github.com/tianqinzhan-del/credit-risk-strategy/archive/refs/heads/main.zip)

**每月只复核 10% 的新放企业贷款，应该优先看哪几笔？** 我用美国 SBA 7(a) 的 310,511 笔公开贷款记录，比较了只按核销概率排序和同时考虑原获批金额的效果。固定名额后，后者少覆盖 20 笔核销，多覆盖 593.88 万美元历史毛核销额。两份名单都漏掉了获批额超过 35 万美元的全部 13 笔核销。

[![月度复核回测，点击查看在线交互看板](docs/preview.png)](https://tianqinzhan-del.github.io/credit-risk-strategy/)

## 同样的复核名额，两种排法

我把复核时间定在首次放款的月末，只看当时还在账的贷款。2023 年 7 月至 2024 年 6 月共 54,210 笔，按月向下取整后有 5,415 个名额。往后看 730 天，全部贷款里有 532 笔核销，毛核销额合计 4,690.81 万美元。下面两列覆盖率分别用这两个数作分母。

| 排序依据 | 名单内核销笔数 | 笔数召回率 | 名单内毛核销额（万美元） | 金额覆盖率 |
|---|---:|---:|---:|---:|
| 提升树，按 p 排 | 185 | 34.77% | 522.30 | 11.13% |
| 提升树，按 p² × A 排 | 165 | 31.02% | 1,116.19 | 23.80% |
| 逻辑回归，按 p² × A 排 | 147 | 27.63% | 1,060.46 | 22.61% |
| 按获批金额 A 排 | 3 | 0.56% | 468.59 | 9.99% |

p 是校准后的核销概率，A 是原获批金额。按 p² × A 排和按 p × √A 排的顺序相同。这样既考虑了金额，又减弱了极大额度对排名的影响。公式只用来排队。

拿表中前两行比较，加上金额后，名单里少了 20 笔核销，覆盖的毛核销额却多了 593.88 万美元。把两份名单按贷款编号对齐，有 3,195 笔相同。换出的 2,220 笔贷款中有 74 笔核销，换进来的只有 54 笔。

我按获批额分了三档。5 万美元及以下的贷款少覆盖 168.27 万美元，超过 5 万至 35 万美元这一档多覆盖 762.16 万美元，更大额的一档没有变化。差值按未舍入金额计算。可以从[名单交叉统计 SQL](sql/06_probability_overlap.sql)和[分档明细](reports/probability_overlap.csv)复算。档案里没有人工复核记录，没法据此计算能挽回多少钱。

我对这份名单最大的顾虑是大额贷款。获批额超过 35 万美元的 16,231 笔贷款里，只有 21 笔排进前 10%，后来核销的 13 笔全漏了。看到这个结果后，我又[试算了预留名额](docs/reserve.md)。拿出复核名额的 5% 给大额贷款，要换进 245 笔，只多找到 1 笔核销，还挤掉了原来能找到的 2 笔。要确定是否预留，还得换一批贷款验证。

## 几处可以直接核对的结果

可以直接打开[在线版](https://tianqinzhan-del.github.io/credit-risk-strategy/)，也可以下载仓库后用浏览器打开 `reports/dashboard.html`。原始数据口径和统计检验见[数据说明](docs/source.md)、[模型验证](docs/model.md)、[策略回测](docs/policy.md)、[大额贷款试算](docs/reserve.md)和[2023 年 8 月复盘](docs/operations.md)。

- 「回测结果」可以切换笔数和金额。「名额试算」可以把复核比例改成 5%、10%、15% 或 20%。大额预留单独计算，总复核比例固定为 10%。
- 「跨期监测」里看提升树的 2023 年 8 月批次。预测核销 43.44 笔，实际 57 笔。把观察日期调回 2024 年 6 月底，各批次都没满 730 天，暂时看不到实际结果。
- 「单笔复算」中，2024 年 6 月最后一个名额是第 491 位，编号 88807。第 492 位就排在名单外。下面三条命令分别查当月前两名、这笔贷款的分数和它后来的核销记录。

在解压后的项目根目录执行，查档只用 Python 标准库。

~~~sh
python review.py --month 2024-06 --limit 2
python review.py --loan 88807
python review.py --loan 88807 --outcomes
~~~

## 样本和方法

[美国小企业管理局公开档案](https://data.sba.gov/dataset/7a-504-foia)的两份 7(a) 文件共 949,395 行，快照日期为 2026 年 9 月 30 日。按首次放款月选出 310,641 笔，检查日期、月末状态及核销记录后留下 310,511 笔。同一家企业可能有多笔贷款。

我用 2012 至 2015 年的贷款训练模型，2018 年的贷款校准概率，再用 2021 年上半年的样本比较 7 种排序。笔数召回率和金额覆盖率各占一半，选出提升树的 p² × A 后固定公式，最后回测表中的 12 个月。各阶段之间留足 730 天，避免提前使用还没发生的核销。选择期只有 47 笔核销，换一个时期，选出的公式也可能变。

- **模型差异。** 提升树和逻辑回归的测试 AUC 分别为 0.7801 和 0.7772。两者之差的配对 DeLong 95% 置信区间为 [−0.0040, 0.0099]，这批样本看不出谁稳定占优。提升树的平均精确率为 3.27%。按 p² × A 选出的名单里，3.05% 的贷款后来核销，全体贷款为 0.98%。
- **历史记录的局限。** 同一份快照看不出历次修订和补报时间。我没法确认合同期限是否被事后改过，因此没有把它放进模型。另有 6 笔贷款的核销时间存疑，将它们放回队列重排，并枚举所有可能的核销结果后，笔数召回率在 30.73% 至 31.14% 之间。

## 复现

包内保留了[去掉直接身份字段的派生表](data/sba_month_end.csv.gz)和[原始文件清单及校验值](data/sba_manifest.json)。日常重跑直接读派生表。若要从 SBA 原始 CSV 开始，见[数据处理步骤](docs/source.md)。

以下命令在 Windows、Python 3.13.9 和[这些依赖版本](requirements.txt)下验证过。建议放在独立虚拟环境中运行。

~~~sh
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
~~~

第二条会更新 `reports` 并在本地生成模型文件。想保留原结果，可以改用 `python run.py --out rerun`，再用 `python review.py --db rerun/review.sqlite --loan 88807` 查询。集成测试默认读取 `reports`。修改看板后运行 `python publish.py`，把离线报告同步到静态展示页。

| 环节 | 代码和结果 |
|---|---|
| 样本与特征 | [月末名单及利率分位](sql/01_cohort.sql) · [核销标签](sql/02_features.sql) · [各步筛选笔数](reports/data_audit.json) |
| 训练与校准 | [模型代码](src/model.py) · [模型指标](reports/model_metrics.csv) · [利率敏感性](reports/rate_sensitivity.csv) · [校准分箱](reports/calibration.csv) |
| 名额分配 | [七种排序](src/policy.py) · [逐月回测](reports/policy_monthly.csv) · [四种复核比例](reports/policy_sensitivity.csv) · [按金额分组](reports/policy_size_segments.csv) |
| 逐笔核对 | [先排队](sql/03_frozen_queue.sql) · [再关联核销记录](sql/04_audit.sql) · [SQLite 数据库](reports/review.sqlite) · [未知结果试算](reports/audit.json) |
| 监测 | [月末分数](reports/score_monitor_at_close.csv) · [满 730 天后的表现](reports/score_monitor.csv) · [偏差拆分 SQL](sql/05_calibration_gap.sql) · [各档偏差](reports/calibration_gap.csv) |

## 关于跨境商户

SBA 样本只覆盖已放款贷款，不能推断拒件表现或审批通过率。测试期能按项目名称识别的三类贸易贷款只有 223 笔，其中 1 笔核销。仅凭这些记录，很难判断跨境支付商户的信用风险。

另附的[商户结算演练](extension/merchant_demo/README.md)用 36,000 笔模拟申请检查结算字段出错时有多少笔决策会变、怎样从账本复算、哪些情况需要人工处理。模拟数据、模型和结果均单独存放。运行命令为 `python -B extension/merchant_demo/run.py`。
