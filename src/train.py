# src/train.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 从 scikit-learn 库中导入我们需要的模块
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_evaluate():
    """主函数：加载数据、训练模型并评估"""

    # --- 1. 加载数据 ---
    print("Step 1: Loading data...")
    # 从项目根目录的相对路径加载
    file_path = 'data/synthetic_load_data.csv'
    df = pd.read_csv(file_path)

    # 确保小时数据是数值类型
    hour_columns = [f'hour_{i}' for i in range(24)]
    df[hour_columns] = df[hour_columns].astype(float)
    print("Data loaded successfully. Shape:", df.shape)

    # --- 2. 特征与标签分离 (X/y Split) ---
    print("\nStep 2: Separating features (X) and target (y)...")
    X = df[hour_columns]  # 特征 (24小时用电数据)
    y = df['status']      # 目标标签 (运行状态)

    # --- 3. 训练集与测试集切分 (Train/Test Split) ---
    print("\nStep 3: Splitting data into training and testing sets...")
    # 80% 训练, 20% 测试
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {len(X_train)} samples")
    print(f"Testing set size: {len(X_test)} samples")

    # --- 4. 模型训练 (Fit) ---
    print("\nStep 4: Training the RandomForestClassifier model...")
    # 初始化随机森林分类器
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    # 使用训练数据对模型进行训练
    model.fit(X_train, y_train)
    print("Model training complete!")

    # (替换掉原来的 Step 5 和 Step 6)

    # --- 5. 准备评估图表 (在内存中) ---
    print("\nStep 5: Evaluating the model and preparing plots...")
    y_pred = model.predict(X_test)

    # a. 计算准确率
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy on Test Set: {accuracy:.4f}")

    # b. 打印详细的分类报告
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # c. 准备混淆矩阵图 (Figure 1)
    print("\nPreparing Confusion Matrix plot...")
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    plt.figure(1, figsize=(8, 6))  # 给第一个图编号为 1
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Status')
    plt.xlabel('Predicted Status')
    # 注意：这里的 plt.show() 已经被移除了

    # (替换掉原来的 Step 6 和 Step 7)

    # --- 6. 准备特征重要性分析图 (在内存中) ---
    print("\nStep 6: Analyzing feature importances and preparing plot...")
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': importances
    }).sort_values('importance', ascending=False)

    print("\nTop 10 most important features (hours):")
    print(feature_importance_df.head(10))

    # d. 准备特征重要性图 (Figure 2)
    plt.figure(2, figsize=(12, 8))
    # vvv --- 就是修改下面这一行 --- vvv
    sns.barplot(x='importance', y='feature', data=feature_importance_df, palette='viridis', hue='feature', legend=False)
    # ^^^ --- 就是修改上面这一行 --- ^^^
    plt.title('Feature Importance of Hourly Power Load')
    plt.xlabel('Importance Score')
    plt.ylabel('Hour of Day')

    # --- 7. 显示所有准备好的图 ---
    print("\nDisplaying all plots...")
    plt.show()

if __name__ == '__main__':
    train_and_evaluate()

