import argparse
import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import joblib


def load_csv(path):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"文件未找到: {path}")
        raise
    except Exception as e:
        print(f"读取 CSV 出错 ({path}): {e}")
        raise
    return df


def main():
    parser = argparse.ArgumentParser(description='训练并生成提交文件的脚本 (随机森林 baseline)')
    parser.add_argument('--train', default='train.csv', help='训练集 CSV 文件路径')
    parser.add_argument('--test', default='test_public.csv', help='测试集 CSV 文件路径')
    parser.add_argument('--output', default='submission.csv', help='输出提交 CSV 路径')
    parser.add_argument('--model', default='model.joblib', help='保存模型路径')
    parser.add_argument('--target', default='label', help='目标列名')
    parser.add_argument('--test_size', type=float, default=0.2, help='本地验证集比例')
    parser.add_argument('--n_estimators', type=int, default=200, help='随机森林树的数量')
    args = parser.parse_args()

    # 1. 数据读取
    train_df = load_csv(args.train)
    test_df = load_csv(args.test)

    print(f"训练集大小: {train_df.shape}")
    print(f"测试集大小: {test_df.shape}")

    target_col = args.target

    if target_col not in train_df.columns:
        print(f"训练数据中缺少目标列: {target_col}")
        sys.exit(1)

    # 丢弃训练集中的 id（如果存在）
    if 'id' in train_df.columns:
        train_df = train_df.drop('id', axis=1)

    X = train_df.drop(target_col, axis=1)
    y_raw = train_df[target_col]

    # 尝试把所有特征强制转为数值，无法转的变为 NaN，后面用中位数填充
    X = X.apply(pd.to_numeric, errors='coerce')

    # 填充缺失值
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)

    # 标签编码
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # 打印映射
    try:
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print("标签映射关系:", mapping)
    except Exception:
        pass

    # 划分训练/验证
    X_train, X_val, y_train, y_val = train_test_split(X_imp, y, test_size=args.test_size, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=42, n_jobs=-1)
    print("正在训练模型...")
    clf.fit(X_train, y_train)

    # 验证
    val_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, val_pred)
    print(f"---------------------------------------")
    print(f"本地验证集准确率 (Accuracy): {acc:.4f}")
    print(f"---------------------------------------")

    # 特征重要性：仅在原始列存在时打印（因为我们可能有 numpy array）
    if hasattr(X, 'columns'):
        try:
            importances = pd.Series(clf.feature_importances_, index=X.columns)
            print("最重要的3个特征:\n", importances.sort_values(ascending=False).head(3))
        except Exception:
            pass

    # 测试集处理
    if 'id' in test_df.columns:
        submit_ids = test_df['id']
        X_test = test_df.drop('id', axis=1)
    else:
        submit_ids = range(len(test_df))
        X_test = test_df.copy()

    # 保证测试集列与训练集一致：reindex 会为缺失列填 NaN，额外列会被丢弃
    X_test = X_test.reindex(columns=X.columns)
    X_test = X_test.apply(pd.to_numeric, errors='coerce')
    X_test_imp = imputer.transform(X_test)

    final_pred = clf.predict(X_test_imp)

    # 根据原始标签类型决定是否反编码
    if le.classes_.dtype.kind in ('O', 'U', 'S'):
        try:
            final_pred_labels = le.inverse_transform(final_pred)
        except Exception:
            final_pred_labels = final_pred
    else:
        final_pred_labels = final_pred

    submission = pd.DataFrame({'id': submit_ids, 'label': final_pred_labels})
    submission.to_csv(args.output, index=False)
    print(f"已生成提交文件: {args.output}")

    # 保存模型和预处理器
    try:
        joblib.dump({'model': clf, 'imputer': imputer, 'label_encoder': le}, args.model)
        print(f"已保存模型到: {args.model}")
    except Exception as e:
        print(f"保存模型失败: {e}")


if __name__ == '__main__':
    main()