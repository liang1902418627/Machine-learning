import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import miceforest as mf
from sklearn.metrics import (
    confusion_matrix,
    cohen_kappa_score,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split
import shap
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
import seaborn as sns  # seaborn用于美化图表

# 1. 读入数据
df_taxonomy = pd.read_csv(r"data\HMP2_taxonomy.tsv", sep="\t")  # 根据实际文件名修改
df_meta = pd.read_csv(r"data\HMP2_metadata.tsv", sep="\t")  # 根据实际文件名修改
for name in df_meta.columns:
    print(name)

for name in df_taxonomy.columns:
    print(name)

df_meta.head()
df_meta[["dysbiosis_binary"]].value_counts()
# 合并数据
df_merge = pd.merge(
    df_meta[["ID", "dysbiosis_binary", "age"]], df_taxonomy, on="ID", how="inner"
)  # 根据实际需要选择合并方式


# 2. 数据预处理
# 选择特征和标签
# 检查是否存在缺失值
if df_merge.isnull().values.any():
    print("数据中存在缺失值，请处理后再继续。")
# 将字符型变量改为数值型
df_merge["dysbiosis_binary"].value_counts()
df_merge["dysbiosis_binary"] = df_merge["dysbiosis_binary"].map({"No": 0, "Yes": 1})
# 删除ID
df_merge.drop(columns=["ID"], inplace=True)
print("\nData types of variables in the merged dataframe:")
print(df_merge.dtypes)

# 对数据进行随机森林法多重插补
kds = mf.ImputationKernel(df_merge, save_all_iterations_data=True, random_state=42)
kds.mice(3)
df_filled = kds.complete_data()
# 3. 特征选择
# 选择特征和标签
X = df_filled.drop(columns=["dysbiosis_binary"])
y = df_filled["dysbiosis_binary"]
print("特征数量：", len(X.columns))
# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 对训练集进行过采样
# 5. 对训练集进行过采样（仅对训练集！）
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# 检查采样后类别分布
print("过采样后训练集类别分布：")
print(pd.Series(y_train_res).value_counts())

# 5. 训练随机森林
rf = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    min_samples_split=0.05,
    max_features=0.7,
    min_impurity_decrease=0.01,  # 防止过拟合
    n_jobs=1,  # 设置为1以避免多线程问题
    class_weight="balanced",
    random_state=42,
)

rf.fit(X_train_res, y_train_res)

# 6. 预测、评估
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
kappa = cohen_kappa_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("混淆矩阵：\n", cm)
print("\nKappa一致性检验：", kappa)
print("\n分类报告：\n", report)

# 7. ROC曲线和AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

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


# 1. 创建解释器（推荐用训练集的rf和X_train_res）
explainer = shap.TreeExplainer(rf)
shap_values_train = explainer.shap_values(X_train_res)

# 2. 获取正类的SHAP值
shap_values_class1 = shap_values_train[:, :, 1]  # shape: (2116, 88)

# 打印关键信息
print("shap_values_class1 shape:", np.shape(shap_values_class1))
print("X_train_res shape:", X_train_res.shape)

# 检查shape是否匹配
assert shap_values_class1.shape[0] == X_train_res.shape[0], "样本数不匹配"
assert shap_values_class1.shape[1] == X_train_res.shape[1], "特征数不匹配"

# =========2. 可视化特征重要性（条形图，正类shap值）=====================
# 只展示前10重要特征
plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values_class1, X_train_res, plot_type="bar", show=False, max_display=10
)
ax = plt.gca()
# 可调节 x 轴范围，如需自动取最大值可用下行，否则固定手动范围
# ax.set_xlim(0, np.abs(shap_values_class1).max() * 1.01)
ax.set_xlim(0, 0.25)
plt.title("SHAP Bar Plot (Train Set, Positive Class)")
plt.xlabel("mean(|SHAP value|) (impact on model output)")
plt.tight_layout()
plt.savefig("shap_bar_plot_train.pdf", dpi=300)
plt.show()
# ======3. 可视化重要特征的分布（蜂群图，推荐用测试集和正类shap值）====================
shap_values_test = explainer.shap_values(X_test)
shap_values_class1_test = shap_values_test[:, :, 1]  # shape: (529, 88)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_class1_test, X_test, show=False, max_display=10)
plt.title("SHAP Beeswarm Plot (Test Set)")
plt.tight_layout()
plt.savefig("shap_beeswarm_plot_test.png", dpi=300)
plt.show()

# =======选择被模型真正“选中”的特征========
# 这里“选中”通常指特征重要性大于0的特征（即模型有利用到的特征）

importances = rf.feature_importances_
feature_names = X_train_res.columns  # 若X_train_res是DataFrame，否则用X.columns

# 组合成DataFrame
feat_imp = pd.DataFrame({"feature": feature_names, "importance": importances})

# 只保留重要性大于0的特征
selected_features = feat_imp[feat_imp["importance"] > 0].sort_values(
    by="importance", ascending=False
)
print("被模型选中的特征（重要性>0）:")
print(selected_features)

# 如需输出被选中特征列表
selected_feature_list = selected_features["feature"].tolist()
print("被模型选中的特征名列表：", selected_feature_list)

# 如需保存为csv
selected_features.to_csv("selected_features_by_rf.csv", index=False)
# ========Force plot可视化单个样本的SHAP值========
# 取一个样本（如第1个）
sample_idx = 0
sample_data = X_train_res.iloc[
    sample_idx : sample_idx + 1
]  # 保留DataFrame格式，便于展示特征名
sample_shap = shap_values_class1[sample_idx]

# Force plot 需要 explainer.expected_value 和该样本的 shap 值
# 新版shap返回expected_value为数组，类别1用[1]
expected_value = (
    explainer.expected_value[1]
    if isinstance(explainer.expected_value, (list, np.ndarray))
    else explainer.expected_value
)

shap.initjs()  # 初始化JS可视化（Jupyter可用）
force_plot = shap.force_plot(
    expected_value,
    sample_shap,
    sample_data,
    matplotlib=True,  # 若在notebook以外环境，推荐用matplotlib静态图
)
plt.title("SHAP Force Plot for Sample Index {}".format(sample_idx))
plt.savefig("shap_force_plot_sample{}.png".format(sample_idx), dpi=300)
plt.show()

# ========waterfall plot ==========
# waterfall_plot 只支持单一样本
# 取同一个样本（如第1个）
sample_idx = 0
sample_data = X_train_res.iloc[sample_idx]
sample_shap = shap_values_class1[sample_idx]

# waterfall_plot 需要 expected_value, sample_shap, 和特征名
expected_value = (
    explainer.expected_value[1]
    if isinstance(explainer.expected_value, (list, np.ndarray))
    else explainer.expected_value
)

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

# ========Scatter plot (单个特征)，x轴表示特征值，两个y轴都表示shap值=======

# 选择一个特征（如第一个重要特征）
feature_to_plot = selected_feature_list[0]  # 或直接指定特征名，如 "age"

# 获取该特征在训练集的数值
feature_values = X_train_res[feature_to_plot]
# 获取该特征对应的SHAP值
feature_shap_values = shap_values_class1[
    :, X_train_res.columns.get_loc(feature_to_plot)
]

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

# 可选：增加回归线
sns.regplot(x=feature_values, y=feature_shap_values, scatter=False, color="orange")

plt.tight_layout()
plt.savefig(f"shap_scatter_plot_{feature_to_plot}.pdf", dpi=300)
plt.show()

# ======Scatter plot (两个特征之间的交互效应)========
# 选择两个特征（如前两个重要特征，也可以自定义）
feature_x = selected_feature_list[0]  # x轴特征
feature_y = selected_feature_list[1]  # y轴特征

# 获取特征值
x_values = X_train_res[feature_x]
y_values = X_train_res[feature_y]

# 获取shap interaction value
# 计算SHAP交互值：shap.TreeExplainer有interaction_values方法
shap_interaction_values = explainer.shap_interaction_values(X_train_res)

# 对于二分类，shap_interaction_values shape: (n_samples, n_features, n_features, 2)
# 取正类（1），并取两个特征之间的交互值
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
