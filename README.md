# House Price Prediction — DNN vs Random Forest

Comparing Deep Neural Network vs Random Forest for house price prediction on Kaggle's dataset. Covers feature engineering, K-Fold CV, and hyperparameter tuning with detailed explanations of every concept.

## Dataset

[Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

- 1460 training samples, 1459 test samples
- 79 features (numeric + categorical)
- Target: SalePrice

## Models Built

### 1. Deep Neural Network (TensorFlow/Keras)
- Architecture: Input → 256 → 128 → 64 → 32 → 1
- Techniques: BatchNormalization, Dropout, ReLU activation
- Optimizer: Adam with ReduceLROnPlateau scheduler
- Early Stopping to prevent overfitting
- 5-Fold Cross Validation

### 2. Random Forest Regressor (scikit-learn)
- 500 trees with bootstrap aggregation
- Smart feature engineering (12 new features)
- Domain-aware missing value handling
- Hyperparameter tuning via RandomizedSearchCV
- 5-Fold Cross Validation

## Feature Engineering (Random Forest Pipeline)

- **Age features:** HouseAge, RemodAge, IsRemodeled
- **Area features:** TotalSF, TotalPorchSF, TotalBath
- **Binary features:** HasPool, HasGarage, HasFireplace, Has2ndFloor, HasBsmt
- **Interaction:** QualxArea (OverallQual × GrLivArea)
- **Smart imputation:** Neighborhood-specific median for LotFrontage, "None" for absent features

## Key Concepts Covered

- Log transformation of skewed target variable
- StandardScaler for neural networks vs no scaling for trees
- Label Encoding vs Ordinal Encoding
- Dropout and Batch Normalization
- Early Stopping and Learning Rate Scheduling
- Bootstrap Aggregation (Bagging)
- Random Feature Selection (max_features)
- K-Fold Cross Validation
- RandomizedSearchCV for hyperparameter tuning

## Tech Stack

- Python
- TensorFlow / Keras
- scikit-learn
- pandas, numpy, matplotlib

## How to Run

1. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
2. Open the `.py` file in Google Colab or Jupyter Notebook
3. Run all cells sequentially
