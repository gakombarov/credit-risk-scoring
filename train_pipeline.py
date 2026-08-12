import argparse
import logging
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class CreditFeatureAggregator(BaseEstimator, TransformerMixin):
    """
    Трансформер для группировки кредитных историй до уровня уникального клиента (id).
    Фиксирует схему признаков на этапе fit().
    """
    def __init__(self):
        self.feature_cols_ = []
        self.agg_dict_ = {}
        self.expected_columns_ = []

    def fit(self, X, y=None):
        df_cols = list(X.columns)
        self.feature_cols_ = [c for c in df_cols if c not in ['id', 'flag', 'rn']]

        self.agg_dict_ = {'rn': ['count', 'max']}
        for col in self.feature_cols_:
            if col.startswith('is_zero_') or col.endswith('_flag'):
                self.agg_dict_[col] = ['mean', 'sum']
            else:
                self.agg_dict_[col] = ['min', 'max', 'mean', 'std']

        # Вычисляем ожидаемый итоговый список колонок для проверки схемы
        dummy_agg = []
        for col, funcs in self.agg_dict_.items():
            for func in funcs:
                dummy_agg.append(f"{col}_{func}")
        if 'is_zero_loans_5_sum' in dummy_agg and 'rn_count' in dummy_agg:
            dummy_agg.append('clean_loans_ratio')

        self.expected_columns_ = dummy_agg
        return self

    def transform(self, X):
        check_is_fitted(self, attributes=['feature_cols_', 'agg_dict_', 'expected_columns_'])

        # Минимизируем копирование: агрегируем напрямую
        df_agg = X.groupby('id', as_index=True).agg(self.agg_dict_)
        df_agg.columns = [f"{col}_{func}" for col, func in df_agg.columns]

        df_agg = df_agg.fillna(0)

        if 'is_zero_loans_5_sum' in df_agg.columns and 'rn_count' in df_agg.columns:
            df_agg['clean_loans_ratio'] = df_agg['is_zero_loans_5_sum'] / (df_agg['rn_count'] + 1e-5)

        # Гарантируем строгий порядок и наличие всех колонок, обученных в fit
        df_agg = df_agg.reindex(columns=self.expected_columns_, fill_value=0)

        return df_agg

class CreditRiskEnsemble(BaseEstimator):
    """
    Ансамблевая модель LightGBM + CatBoost с поддержкой Scikit-Learn API.
    """
    def __init__(self, weight_lgbm=0.5, weight_cat=0.5):
        self.weight_lgbm = weight_lgbm
        self.weight_cat = weight_cat
        self.lgbm_model = LGBMClassifier(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            random_state=42,
            n_jobs=-1
        )
        self.cat_model = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.03,
            depth=6,
            eval_metric='AUC',
            random_seed=42,
            thread_count=-1,
            verbose=0
        )

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        logging.info("Обучение LightGBM...")
        self.lgbm_model.fit(X, y)

        logging.info("Обучение CatBoost...")
        self.cat_model.fit(X, y)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, attributes=['classes_', 'n_features_in_'])
        p_lgbm = self.lgbm_model.predict_proba(X)[:, 1]
        p_cat = self.cat_model.predict_proba(X)[:, 1]
        p_ensemble = self.weight_lgbm * p_lgbm + self.weight_cat * p_cat
        return np.vstack([1 - p_ensemble, p_ensemble]).T

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

def make_pipeline():
    return Pipeline([
        ('aggregator', CreditFeatureAggregator()),
        ('ensemble', CreditRiskEnsemble())
    ])

def run(data_path: str, model_output_path: str, preds_output_path: str):
    logging.info(f"Загрузка данных из {data_path}...")
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
    else:
        raise ValueError("Unsupported file format. Please provide a .csv or .parquet file.")

    # Извлечение уникальной маски таргета без дублей по ID
    target_map = df[['id', 'flag']].drop_duplicates(subset=['id']).set_index('id')

    pipeline = make_pipeline()

    logging.info("Запуск полного цикла подготовки признаков и обучения ансамбля...")
    # X передается целиком, агрегатор сам отфильтрует ненужное
    X_raw = df.drop(columns=['flag'], errors='ignore')

    # Фитируем пайплайн
    pipeline.fit(X_raw, target_map.loc[X_raw['id'].unique(), 'flag'].values)

    logging.info(f"Сохранение обученного пайплайна в {model_output_path}...")
    joblib.dump(pipeline, model_output_path)

    logging.info("Генерация финальных предсказаний...")

    # Чтобы избежать рассогласования индексов, извлекаем трансформированный df с ID в индексе
    X_agg = pipeline.named_steps['aggregator'].transform(X_raw)
    probs = pipeline.named_steps['ensemble'].predict_proba(X_agg)[:, 1]

    preds_df = pd.DataFrame({
        'id': X_agg.index,
        'default_probability': probs
    })

    preds_df.to_csv(preds_output_path, index=False)
    logging.info(f"Предикты сохранены в {preds_output_path}. Готово.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Credit Risk Pipeline Trainer")
    parser.add_argument('--data', type=str, required=True, help="Путь к обучающему файлу (parquet/csv)")
    parser.add_argument('--model-out', type=str, default='credit_risk_pipeline.pkl', help="Выходной pkl файл")
    parser.add_argument('--preds-out', type=str, default='test_predictions.csv', help="Выходной csv с предиктами")

    args = parser.parse_args()
    run(args.data, args.model_out, args.preds_out)