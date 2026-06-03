 信用评分卡建模 | Credit Scorecard

> 基于 Kaggle "Give Me Some Credit" 数据集,构建一张可解释的信用风险评分卡:
> 完整走通 数据清洗 → 特征分箱(WOE/IV) → 逻辑回归 → 模型评估(KS/AUC) → 评分卡输出的风控建模流程。

核心结果: 测试集 KS = 0.548,AUC = 0.850(逻辑回归 + WOE 编码);训练集与测试集表现高度一致,无过拟合。

---

 项目背景

银行 / 消费金融在放贷前需要量化每位申请人的违约风险。评分卡(Scorecard)是业内最主流的方案——
用逻辑回归 + WOE 编码,把客户特征转化成一个直观的"信用分",兼顾预测能力与可解释性 / 可监管性。
本项目复现这一完整链路,并对每一步的建模选择做了说明。

 数据

- 来源:[Kaggle — Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)(`cs-training.csv`)
- 规模:150,000 条信贷记录,10 个特征
- 目标变量:`SeriousDlqin2yrs`(1 = 两年内发生 90 天以上严重逾期)
- 特点:样本不均衡(违约客户约占 6.68%),`MonthlyIncome` 缺失约 20%,并含哨兵值与极端离群值

 方法流程

| 步骤        | 做法                                         | 说明                   
|-------------|----------------------------------------------|---------------
| 1. 清洗      | 处理哨兵值 96/98、`age=0`、极端值封顶、缺失填充 | 也是分箱能跑通的前提   
| 2. 特征筛选 | 按 缺失率 / IV / 相关性 剔除                ｜IV < 0.02 视为无区分度 
| 3. 分箱     | 卡方分箱(Chi-merge)                          | 保证坏账率单调         
| 4. WOE 编码 | 各分箱映射为证据权重                         | 评分卡标准前处理       
| 5. 建模     | 逻辑回归(class_weight 处理不均衡)            | 可解释、稳定、可监管     
｜6. 评估     | KS / AUC / KS 分箱                           | 风控核心指标          
| 7. 评分卡   | 系数转标准分值                               | `scorecard.csv`        

 主要结果

- 区分能力:Test KS = 0.548**,AUC = 0.850**(KS 0.4+ 即为良好,0.5+ 为优秀)。
- 泛化稳定:Train KS=0.548 / AUC=0.848 与 Test 几乎一致,模型未过拟合 。
- 最具区分度的特征(按 IV 排序):
  - `RevolvingUtilizationOfUnsecuredLines`(循环额度使用率)IV = 1.15
  - `NumberOfTimes90DaysLate`(90 天逾期次数)IV = 0.84
  - `NumberOfTime30-59DaysPastDueNotWorse` IV = 0.69
  - `age`(年龄)IV = 0.25
- 评分卡分值区间:约 `-12 ~ 523` 分。

[目标分布](figures/target_dist.png)

 关键结论与思考

- 谁最容易违约:循环额度使用率越高、近期有逾期记录的客户,风险显著更高——评分卡中这些分箱扣分最重(如循环使用率最高档扣至 -24 分,有 90 天逾期扣至 -72 分)。年龄越大违约率越低。
- 高 IV 是否信息泄露? 循环使用率、历史逾期次数的 IV 偏高,但这是信贷领域真实的强预测因子,而非泄露——证据是模型在测试集上同样有效(train ≈ test),若为泄露则测试集会崩溃。
- 为什么用逻辑回归而非 XGBoost:风控落地优先可解释性与可监管性,逻辑回归每一分的来源都能向业务和监管讲清;XGBoost 精度或更高但难解释,通常仅作效果上限参照。

 如何运行

```bash
pip install -r requirements.txt
# 将 cs-training.csv 放到 ./data/ 下,然后:
python credit_scorecard.py
```
> 没有数据时脚本会自动用合成数据跑通全流程,便于快速验证环境。

 文件结构

```
credit-scorecard/
├── credit_scorecard.py   # 主流程脚本(清洗 + 分箱 + 建模 + 评分卡)
├── requirements.txt
├── figures/              # 自动生成的图表
├── scorecard.csv         # 导出的评分卡
└── data/                 # 放 cs-training.csv(数据有使用条款,不上传)
```

  后续改进

- [ ] 对 `DebtRatio` 等做分箱单调性微调
- [ ] 加入 PSI 监控分箱稳定性
- [ ] XGBoost benchmark 与 SHAP 可解释性对比

---

*作者:刘埔良 · 悉尼大学金融数据分析硕士*
