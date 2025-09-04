# 随机森林+SHAP 流行病学分析流程代码

---

## 1. 导入依赖库

```python
import pandas as pd               # 数据处理与表格操作的主力库
import numpy as np                # 科学计算库，主要用于数值计算和数组操作
from sklearn.ensemble import RandomForestClassifier  # 随机森林分类器
import miceforest as mf           # 多重插补（MICE）用于缺失值处理
from sklearn.metrics import (     # 评价分类模型用的多种指标
    confusion_matrix,
    cohen_kappa_score,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split # 划分训练集与测试集
import shap                         # 机器学习模型可解释性分析包
import matplotlib.pyplot as plt     # 画图
from imblearn.over_sampling import SMOTE  # 过采样方法，解决类别不均衡
import seaborn as sns               # 美化画图
```

**说明**：这些库涵盖了流行病学数据分析的常用需求，包括数据加载、缺失值处理、建模、评估、可视化和类别不平衡处理。

---

## 2. 数据读入与合并

```python
df_taxonomy = pd.read_csv(r"data\HMP2_taxonomy.tsv", sep="\t")  # 读入微生物组丰度表
df_meta = pd.read_csv(r"data\HMP2_metadata.tsv", sep="\t")      # 读入元数据表
for name in df_meta.columns:
    print(name)   # 打印元数据表的所有列名，便于后续选择分析用的变量
for name in df_taxonomy.columns:
    print(name)   # 打印丰度表的所有列名
```

```python
df_meta.head()  # 显示元数据表前5行，便于理解表结构
df_meta[["dysbiosis_binary"]].value_counts() # 查看标签变量（是否失衡）
```

```python
df_merge = pd.merge(
    df_meta[["ID", "dysbiosis_binary", "age"]], # 只保留需要的元数据列
    df_taxonomy,                                # 微生物组丰度表
    on="ID", how="inner"                        # 按ID内连接，保留共有样本
)
```

**说明**：

- 先读入数据，并通过 ID 内连接合并，保证分析用的样本有完整信息。
- 查看变量名和标签分布，帮助后续变量选择和失衡处理。

---

## 3. 数据预处理

```python
if df_merge.isnull().values.any():
    print("数据中存在缺失值，请处理后再继续。")  # 检查合并后是否有缺失值
```

```python
df_merge["dysbiosis_binary"].value_counts()    # 再次查看目标变量的分布
df_merge["dysbiosis_binary"] = df_merge["dysbiosis_binary"].map({"No": 0, "Yes": 1}) # 标签变量转为0/1数值
df_merge.drop(columns=["ID"], inplace=True)    # 删除ID列，避免建模时引入无效特征
print("\nData types of variables in the merged dataframe:")
print(df_merge.dtypes)                         # 检查每列数据类型，确保建模兼容
```

**说明**：

- 标签变量必须转为数值型（0/1），否则建模会报错。
- ID 列仅为索引，无分析意义，须删除。

---

## 4. 多重插补处理缺失值

```python
kds = mf.ImputationKernel(df_merge, save_all_iterations_data=True, random_state=42) # 构建插补内核
kds.mice(3)                    # 进行3轮MICE插补
df_filled = kds.complete_data()# 得到插补后的完整数据集
```

**说明**：

- MICE（多重插补）可根据数据分布用多轮模型填补缺失，适用于流行病学数据常见缺失。
- `random_state`保证结果可复现。

---

## 5. 特征选择、训练集测试集划分及过采样

```python
X = df_filled.drop(columns=["dysbiosis_binary"]) # 特征矩阵（去掉标签）
y = df_filled["dysbiosis_binary"]                # 标签向量
print("特征数量：", len(X.columns))
```

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y # 按8:2分，分层采样确保类别比例一致
)
```

```python
smote = SMOTE(random_state=42)            # 初始化SMOTE过采样器
X_train_res, y_train_res = smote.fit_resample(X_train, y_train) # 仅对训练集过采样
print("过采样后训练集类别分布：")
print(pd.Series(y_train_res).value_counts())  # 检查类别是否平衡
```

**说明**：

- SMOTE 通过合成少数类新样本，解决类别不平衡，提高模型对少数类识别能力。
- 过采样仅对训练集做，不能泄漏测试集信息。

---

## 6. 随机森林建模

```python
rf = RandomForestClassifier(
    n_estimators=100,            # 森林中树的数量
    criterion="gini",            # 分裂标准，基尼系数
    min_samples_split=0.05,      # 节点最小分裂比例（防止过拟合）
    max_features=0.7,            # 每棵树最大选用特征比例
    min_impurity_decrease=0.01,  # 分裂所需最小纯度提升
    n_jobs=1,                    # 并行线程数，1避免多线程问题
    class_weight="balanced",     # 自动调整类别权重
    random_state=42,
)
rf.fit(X_train_res, y_train_res) # 训练模型
```

**说明**：

- 设置多种防止过拟合的参数，适合高维但样本量不大的流行病学数据。
- `class_weight="balanced"`进一步处理类别不均衡。

---

## 7. 模型预测与评估

```python
y_pred = rf.predict(X_test)               # 测试集预测标签
y_prob = rf.predict_proba(X_test)[:, 1]   # 预测为1的概率（用于AUC/ROC曲线）
```

```python
cm = confusion_matrix(y_test, y_pred)     # 混淆矩阵
kappa = cohen_kappa_score(y_test, y_pred) # Kappa一致性
report = classification_report(y_test, y_pred) # 精细化分类指标
print("混淆矩阵：\n", cm)
print("\nKappa一致性检验：", kappa)
print("\n分类报告：\n", report)
```

```python
fpr, tpr, thresholds = roc_curve(y_test, y_prob) # 计算ROC
roc_auc = auc(fpr, tpr)                          # 计算AUC
plt.figure()
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)
plt.show()
```

**说明**：

- 综合多种指标，全面衡量模型性能。
- ROC 曲线和 AUC 是医学领域常用二分类评价标准。

---

## 8. SHAP 解释与特征重要性可视化

```python
explainer = shap.TreeExplainer(rf)          # 用训练好的随机森林创建SHAP解释器
shap_values_train = explainer.shap_values(X_train_res) # 计算训练集SHAP值
shap_values_class1 = shap_values_train[:, :, 1]        # 取出正类（1）的SHAP值
print("shap_values_class1 shape:", np.shape(shap_values_class1))
print("X_train_res shape:", X_train_res.shape)
assert shap_values_class1.shape[0] == X_train_res.shape[0], "样本数不匹配"
assert shap_values_class1.shape[1] == X_train_res.shape[1], "特征数不匹配"
```

**说明**：

- SHAP 值量化每个特征对每个预测的正/负贡献。
- 检查 SHAP 输出形状，确保与输入一致。

**特征重要性条形图（平均绝对 SHAP）**

```python
plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values_class1, X_train_res, plot_type="bar", show=False, max_display=10
)
ax = plt.gca()
ax.set_xlim(0, 0.25)
plt.title("SHAP Bar Plot (Train Set, Positive Class)")
plt.xlabel("mean(|SHAP value|) (impact on model output)")
plt.tight_layout()
plt.savefig("shap_bar_plot_train.pdf", dpi=300)
plt.show()
```

**说明**：

- 展示前 10 重要特征。
- x 轴为特征对预测平均影响力。

**蜂群图展示特征分布及 SHAP 值**

```python
shap_values_test = explainer.shap_values(X_test)
shap_values_class1_test = shap_values_test[:, :, 1]
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_class1_test, X_test, show=False, max_display=10)
plt.title("SHAP Beeswarm Plot (Test Set)")
plt.tight_layout()
plt.savefig("shap_beeswarm_plot_test.png", dpi=300)
plt.show()
```

---

## 9. 重要特征筛选与导出

```python
importances = rf.feature_importances_     # 随机森林特征重要性
feature_names = X_train_res.columns
feat_imp = pd.DataFrame({"feature": feature_names, "importance": importances})
selected_features = feat_imp[feat_imp["importance"] > 0].sort_values(
    by="importance", ascending=False
)
print("被模型选中的特征（重要性>0）:")
print(selected_features)
selected_feature_list = selected_features["feature"].tolist()
print("被模型选中的特征名列表：", selected_feature_list)
selected_features.to_csv("selected_features_by_rf.csv", index=False)
```

**说明**：

- 只保留重要性大于 0 的特征（被树用到），导出 csv 备查。

---

## 10. 单样本 Force plot/Waterfall plot

**Force plot（单个样本 SHAP 分解）**

```python
sample_idx = 0
sample_data = X_train_res.iloc[sample_idx : sample_idx + 1]  # DataFrame格式
sample_shap = shap_values_class1[sample_idx]
expected_value = (
    explainer.expected_value[1]
    if isinstance(explainer.expected_value, (list, np.ndarray))
    else explainer.expected_value
)
shap.initjs()
force_plot = shap.force_plot(
    expected_value,
    sample_shap,
    sample_data,
    matplotlib=True,
)
plt.title("SHAP Force Plot for Sample Index {}".format(sample_idx))
plt.savefig("shap_force_plot_sample{}.png".format(sample_idx), dpi=300)
plt.show()
```

**Waterfall plot（单个样本 SHAP 分解瀑布图）**

```python
sample_data = X_train_res.iloc[sample_idx]
sample_shap = shap_values_class1[sample_idx]
plt.figure(figsize=(8, 6))
shap.plots.waterfall(
    shap.Explanation(
        values=sample_shap,
        base_values=expected_value,
        data=sample_data.values,
        feature_names=sample_data.index,
    )
)
plt.title("SHAP Waterfall Plot for Sample Index {}".format(sample_idx))
plt.savefig("shap_waterfall_plot_sample{}.png".format(sample_idx), dpi=300)
plt.show()
```

**说明**：

- force_plot 和 waterfall_plot 可详细解释单个预测的机制。

---

## 11. 单特征/双特征交互 SHAP 散点图

**单特征 scatter plot**

```python
feature_to_plot = selected_feature_list[0]
feature_values = X_train_res[feature_to_plot]
feature_shap_values = shap_values_class1[:, X_train_res.columns.get_loc(feature_to_plot)]
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=feature_values,
    y=feature_shap_values,
    alpha=0.7,
    color="royalblue",
    edgecolor="w",
    s=60,
)
plt.xlabel(f"{feature_to_plot} (Feature Value)")
plt.ylabel("SHAP Value")
plt.title(f"SHAP Scatter Plot for Feature: {feature_to_plot}")
sns.regplot(x=feature_values, y=feature_shap_values, scatter=False, color="orange")
plt.tight_layout()
plt.savefig(f"shap_scatter_plot_{feature_to_plot}.pdf", dpi=300)
plt.show()
```

**双特征交互 scatter plot**

```python
feature_x = selected_feature_list[0]
feature_y = selected_feature_list[1]
x_values = X_train_res[feature_x]
y_values = X_train_res[feature_y]
shap_interaction_values = explainer.shap_interaction_values(X_train_res)
shap_interaction_class1 = shap_interaction_values[:, :, :, 1]
interaction_xy = shap_interaction_class1[
    :, X_train_res.columns.get_loc(feature_x), X_train_res.columns.get_loc(feature_y)
]
plt.figure(figsize=(8, 6))
sc = plt.scatter(
    x_values,
    y_values,
    c=interaction_xy,
    cmap="coolwarm",
    edgecolor="w",
    s=60,
    alpha=0.8,
)
plt.xlabel(feature_x)
plt.ylabel(feature_y)
plt.title(f"SHAP Interaction between {feature_x} and {feature_y}")
cbar = plt.colorbar(sc)
cbar.set_label("SHAP Interaction Value")
plt.tight_layout()
plt.savefig(f"shap_interaction_scatter_{feature_x}_{feature_y}.pdf", dpi=300)
plt.show()
```

**说明**：

- 单特征 scatter 揭示特征值和预测贡献关系。
- 双特征 scatter 揭示两个特征联合对模型输出的交互影响（颜色深浅）。

---

## 12. 常见问题与技巧

- **plt.savefig() 必须在 plt.show() 之前**，否则图片可能为空。
- **shap.summary_plot(..., show=False)** 之后再 savefig，确保图片保存正确。
- 特征名、样本顺序须与数据一致，否则 SHAP 图像会出错。
- SMOTE 过采样只对训练集，严禁泄露测试数据。
- force_plot 绘制静态图片需加 `matplotlib=True` 参数，否则保存为空。
- 特征较多时，SHAP 交互值计算可能很慢，可只分析前 N 重要特征。

---
