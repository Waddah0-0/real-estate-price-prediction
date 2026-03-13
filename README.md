# PropertyFinder Egypt — Real Estate Price Prediction

A dataset of **39,700+ Egyptian real estate listings** (Buy & Rent) scraped from PropertyFinder Egypt in March 2026, paired with a full data science pipeline that predicts **price per square meter**.

---

## Dataset

Scraped using Playwright from PropertyFinder Egypt's embedded JSON data. Each listing includes:

- **Location**: city, town, district, subdistrict, GPS coordinates (lat/lon)
- **Property specs**: type, area (sqm), bedrooms, bathrooms
- **Price**: in EGP, for both buy and rent categories
- **Amenities**: pool, gym, parking, security, garden, balcony, and more
- **Listing metadata**: furnished status, completion status, verification, premium flags, image count
- **Description**: full text in English and Arabic

### Quick Stats

| Metric | Value |
|---|---|
| Total listings | 39,713 |
| Buy listings | ~19,803 |
| Rent listings | ~19,910 |
| Columns | 53 |
| GPS coverage | 100% |
| Cities | Cairo, Giza, North Coast, Red Sea, Suez, Alexandria |

---

## Pipeline

The notebook `property_price_prediction.ipynb` implements a complete pipeline:

1. **Exploratory Data Analysis** — price distributions, city breakdowns, geographic map, correlation heatmap, temporal trends
2. **Data Cleaning** — column pruning, deduplication, type corrections, IQR outlier removal
3. **Feature Engineering** — amenity flags, target encoding (city/town/district/property type), temporal features, ratio features
4. **Model Training** — Ridge, Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble
5. **Hyperparameter Tuning** — Optuna-based optimization (50 trials) on the best model
6. **SHAP Analysis** — feature importance beeswarm and bar plots, residual diagnostics
7. **Model Export** — final model and scaler saved as `.joblib` files

---

## Quick Start

```bash
pip install xgboost lightgbm catboost shap plotly optuna joblib
jupyter notebook property_price_prediction.ipynb
```

Place `propertyfinder_egypt.csv` in the same directory, or use `/kaggle/input/propertyfinder-egypt/` on Kaggle.

---

## License

Data sourced from propertyfinder.eg for educational and research purposes.
CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike)
