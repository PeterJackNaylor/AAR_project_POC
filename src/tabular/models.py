
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def load_params(key, weight_scaler):
    if key == "RF":
        params = {
            'model': RandomForestClassifier(random_state=42, n_jobs=20, class_weight='balanced'),
            'params': {
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],

                # Ensemble Size
                'n_estimators': [100, 200, 500],

                # Feature Randomness (Key for Random Forest)
                'max_features': ['sqrt', 'log2', 1.0], 
                'bootstrap': [True, False]
            }
        }
    elif key == "DT":
        params = {
            'model': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
            'params': {
                'max_depth': [5, 10, 20, None], # Crucial for single tree overfitting
                'min_samples_split': [2, 5, 10, 20],
                'min_samples_leaf': [1, 2, 5, 10],

                # Feature Randomness
                'max_features': ['sqrt', 'log2', None], 
                
                # Splitting Criterion
                'criterion': ['gini', 'entropy'] #
            }
        }
    elif key == "XGB":
        params = {
            'model': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss', n_jobs=20, 
                                scale_pos_weight = weight_scaler ), # weighting 
            'params': {
                'n_estimators': [100, 300, 500],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.7, 0.9, 1.0],

                # Tree Structure & Regularization
                'max_depth': [3, 5, 7],
                'colsample_bytree': [0.7, 1.0], 
                'gamma': [0, 0.1, 0.5],
            }
        }
    else:
        raise ValueError(f"Unknown model key: {key}")
    
    return params
