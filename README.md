# 石化产品运输与仓储：工况感知传感器级可信度研究

## 论文补充材料

IEEE Sensors Journal 投稿版补充材料共 4 页，包含 Tables S1–S3 和 Figs. S1–S2。图表对应正文第 IV-A、IV-D 和 IV-E 节，涵盖残差检测、时间累积与工况切换重置、不同故障时长下的检测与恢复、六种模拟场景下的温度暴露代理预测，以及不同故障组合下的检出率比较。

- [英文补充材料 PDF](supplementary/Supplementary_Material.pdf)
- [补充材料索引与复现说明](supplementary/README.md)，含各图表对应的正文位置和冻结的实验数据来源
- [Tables S1–S3 和 Fig. S1 的数值核对报告](supplementary/VERIFICATION.md)，含历史舍入说明

## RQ3：两种评分用法与对应结果

论文第 IV-E 节报告 **10 月 30 日的选择性修正确认实验**，预测目标为模拟的未来温度暴露代理指标。在六个等权场景中，每个数据种子先平均两次优化运行，再对五个种子作配对比较。选择性修正（SG）的平均绝对误差比保留原始读数（N）低 1.123%，比按随机评分轨迹修正（SR）低 1.100%。SG−N 和 SG−SR 的近似 95% 配对区间分别为 [−0.031127, −0.005387] 和 [−0.033160, −0.002602]。分开看，第一次运行的两项区间均含 0，第二次均低于 0。区间反映这两次运行平均后五个数据种子间的变异，无法单独估计初始化效应。65 个模型锁定后才在独立命名空间 `2026103001` 生成 2,500 个测试批次。[实验结果](docs/RQ3_CONFIRMATION_FINDINGS_20261030.md) · [设计与统计方法](docs/RQ3_CONFIRMATION_METHODS_HANDOFF_20261030.md)

**10 月 23 日的早期实验**将真实评分作为附加特征输入预测器。相对无评分和随机评分，MAE 配对差分别为 +0.00850 和 +0.00198，两项 95% 区间均含 0，稳定增益未获支持。该实验的软件测试曾读取旧命名空间 `20261023` 中种子 42 的前 8 个测试样本，其中 4 个产生临时指标。在查看研究测试指标前，正式评估切换至独立命名空间 `2026102301`，100 个模型的哈希保持一致。两套测试集的性能未作比较。[早期实验及修正说明](docs/RQ3_SHARED_FAULT_TEACHER_REVIEW_20261023.md) · [修正提交](https://github.com/yanyan72/potrochemical/commit/cff769f2676653d980d6b587afebf3c3cb6d563b) · [当时的阶段验收报告](docs/PAPER_STAGE_ACCEPTANCE_20261023.md)

以下为 9 月评分组件的交付记录。

用户于2026-09-18确认：当前聚焦运输、仓储，生产环节仅作未来推广；先推进模拟算法，真实数据后续提供。项目与论文分开验收。

## v0.1 已收尾（2026-09-27）

当前交付为可复用的**模拟传感器评分组件**：统一模型加载/批量评分/输入校验、六轮开发实验及最终保留集评价。93项测试通过，最终215个产物哈希核验通过。该版本的验收范围为模拟传感器评分。

- [整个项目总报告](docs/PROJECT_FINAL_REPORT.md)
- [评分组件使用指南](docs/SCORING_GUIDE.md)
- [最终评价协议](docs/FINAL_EVALUATION_PROTOCOL.md)
- [最终结果与复现元数据](results/scoring_release/scoring_v01_20260927_final/metadata.json)

安装下文requirements-core后，在仓库根目录运行：

```bash
python -m src.score_batch --model examples/scoring/model.json \
  --observations examples/scoring/observations.csv \
  --contract examples/scoring/contract.json --output results/my_first_score
```

输出目录须为新目录。默认分工况边际EWMA(alpha=.2、q99、reset)，分数不是正确概率或质量值。使用完整轨迹，未知/缺失返回不可用；演示模型只适用于模拟契约。

## 当前可运行内容

- 历史M0–M4：四变量模拟、污染注入、预处理、单一normal工况全局可信度及E1评价。
- 新储运E1b：独立的温度/相对湿度/振动示意基准，仓储/平稳运输/颠簸运输三种固定状态，完整序列均衡划分。
- 储运E1c：10个成对压力场景，弱偏置/污染比例/双通道/工况延迟，5种子分层与配对结果、完整故障集合评价。
- 储运E1d：复用E1c数据，逐点与因果EWMA对照、独立校准、事件新告警/延迟/拖尾，5种子消融。
- 储运E1e：完整9步滑动均值对照，共同支持/全时间轴双口径与启动期覆盖；结果未支持替换EWMA，负面证据完整保留。
- 储运E1f：新开发验证集上独立控制事件时长/数量/起点，5种子×12场景及经典CUSUM；固定CUSUM的24组F1均低于EWMA，保留失败证据。
- 储运E1g：同数据同阈值EWMA重置消融；carry改善跨切换检出，但延迟记录恢复后误报严重，保留reset工程默认。
- 五种逐传感器评分对照：单一参考边际、合并参考边际、分工况边际、合并参考条件残差、分工况条件残差。
- 可靠训练序列拟合，另一组训练序列校准q99；5个种子。E1b–E1g只评价开发集；v0.1冻结后完成原E1c test评价，该test已使用，不能再作未见测试。
- 缺失单独报告，不计作数值异常检测成功；记录污染对其他干净通道的牵连误报。

这不是经过产品标定的储运机理模型。状态合法不等于产品安全；一致性分数不是测量正确概率或质量指标。上述评分实验的评价范围是传感器污染检测、定位和恢复。实际产品质量预测和工业性能仍待实测验证。

## 运行

建议Python 3.11。当前评分阶段不需要PyTorch：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-core.txt
python -m pytest -q
python -m src.run_logistics_e1b --config configs/logistics_e1b.yaml
python -m src.run_logistics_robustness --config configs/logistics_e1c.yaml
python -m src.run_temporal_e1d --config configs/logistics_e1d.yaml
python -m src.run_finite_memory_e1e --config configs/logistics_e1e.yaml
python -m src.run_controlled_e1f --config configs/logistics_e1f.yaml
python -m src.run_transition_e1g --config configs/logistics_e1g.yaml
```

结果在唯一的 `results/logistics_e1b/<run_id>/` 中，包含配置、数据、事件、参数、validation分数、逐种子/工况/污染类型指标、汇总和哈希。不能覆盖同名运行。

E1c结果位于 `results/logistics_e1c/<run_id>/`，另含配对差、双视图逐通道分数、PNG/PDF图。

历史命令仍可使用：

```bash
python -m src.generate_phase1 --config configs/milestone0.yaml
python -m src.run_preprocessing --config configs/milestone1_preprocess.yaml
python -m src.run_trust_reference --config configs/milestone2_trust_reference.yaml
python -m src.run_trust_scoring --config configs/milestone3_mahalanobis.yaml
python -m src.run_e1_evaluation --config configs/milestone4_e1_trust.yaml
```

## 阅读顺序与科学范围

- [状态与结果](docs/STATUS.md)
- [项目分阶段验收（与论文分开）](docs/PROJECT_ACCEPTANCE.md)
- [E1g重置消融结果与工程取舍](docs/RESULTS_LOGISTICS_E1G.md)
- [E1g固定阈值配对协议](docs/METHOD_LOGISTICS_E1G.md)
- [E1f受控事件结果与下一步](docs/RESULTS_LOGISTICS_E1F.md)
- [E1f事件配对与CUSUM协议](docs/METHOD_LOGISTICS_E1F.md)
- [E1e有限窗口结果、失败分析与论文对应](docs/RESULTS_LOGISTICS_E1E.md)
- [E1e公平支持与覆盖率协议](docs/METHOD_LOGISTICS_E1E.md)
- [E1d时序消融结果、论文对应与下一步](docs/RESULTS_LOGISTICS_E1D.md)
- [E1d因果累积和事件评价协议](docs/METHOD_LOGISTICS_E1D.md)
- [E1c鲁棒性结果、论文对应与下一步](docs/RESULTS_LOGISTICS_E1C.md)
- [E1c压力实验协议](docs/METHOD_LOGISTICS_E1C.md)
- [储运E1b五种子结果与负面发现](docs/RESULTS_LOGISTICS_E1B.md)
- [研究范围](docs/PROJECT_BRIEF.md)
- [方法定义](docs/METHOD_LOGISTICS_E1B.md)
- [实验协议](docs/EXPERIMENT_PLAN.md)
- [论文主张与证据](docs/PROJECT_EVIDENCE_MATRIX.md)
- [数据规范](docs/DATA_SPEC.md)
- [当前执行计划](docs/plans/current_execplan.md)
- [后续任务](docs/TASKS.md)

RQ1减少工况误报，RQ2定位污染，RQ3检验对质量预测的增益。三个问题分别验证，不用检测结果代替预测结果。真实数据未到位不阻塞RQ1/RQ2原型；质量指标、产品和化验时间尚未确认，不擅自生成新的产品质量真值。物理约束、区块链、生产过程推广均不属于当前实现范围。

主要结果至少5个种子；训练、校准、验证、测试按完整序列互斥；旧数据、旧结果和归档计划保留。
