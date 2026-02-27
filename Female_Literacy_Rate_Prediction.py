# ============================================================
# 🎓 FEMALE LITERACY RATE PREDICTION - Complete ML Project
# ============================================================
# ✅ Auto-generates dataset | ✅ 4 Visualizations | ✅ 4 ML Models
# ✅ One-click run | ✅ No Kaggle required
# ============================================================

# --- 1. INSTALL & IMPORT ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("✅ Libraries loaded successfully!\n")

# ============================================================
# --- 2. AUTO-GENERATE DATASET ---
# ============================================================

n = 500  # number of samples

# Features influencing female literacy
gdp_per_capita        = np.random.uniform(500, 60000, n)
school_enrollment     = np.random.uniform(20, 100, n)     # % primary school enrollment
healthcare_index      = np.random.uniform(10, 100, n)     # 0-100 score
urbanization_rate     = np.random.uniform(5, 100, n)      # % urban population
gender_inequality_idx = np.random.uniform(0.05, 0.85, n)  # lower = more equal
govt_edu_spending     = np.random.uniform(1, 12, n)       # % of GDP
poverty_rate          = np.random.uniform(2, 70, n)       # % below poverty line
internet_access       = np.random.uniform(1, 99, n)       # % with internet
region                = np.random.choice(['Asia', 'Africa', 'Europe', 'Americas', 'Oceania'], n)

# Region encoding effect
region_effect = {'Asia': 5, 'Africa': -15, 'Europe': 20, 'Americas': 10, 'Oceania': 8}
region_vals   = np.array([region_effect[r] for r in region])

# Target: Female Literacy Rate (%)
noise = np.random.normal(0, 3, n)
female_literacy_rate = (
    0.0003  * gdp_per_capita
  + 0.35    * school_enrollment
  + 0.15    * healthcare_index
  + 0.12    * urbanization_rate
  - 18      * gender_inequality_idx
  + 1.2     * govt_edu_spending
  - 0.25    * poverty_rate
  + 0.10    * internet_access
  + region_vals
  + noise
  + 10
)
female_literacy_rate = np.clip(female_literacy_rate, 5, 100)

df = pd.DataFrame({
    'GDP_Per_Capita':        gdp_per_capita,
    'School_Enrollment':     school_enrollment,
    'Healthcare_Index':      healthcare_index,
    'Urbanization_Rate':     urbanization_rate,
    'Gender_Inequality_Idx': gender_inequality_idx,
    'Govt_Edu_Spending':     govt_edu_spending,
    'Poverty_Rate':          poverty_rate,
    'Internet_Access':       internet_access,
    'Region':                region,
    'Female_Literacy_Rate':  female_literacy_rate
})

print(f"✅ Dataset Generated! Shape: {df.shape}")
print(f"\n📋 Dataset Preview:\n")
print(df.head())
print(f"\n📊 Basic Statistics:\n")
print(df.describe().round(2))

# ============================================================
# --- 3. DATA VISUALIZATIONS ---
# ============================================================

fig = plt.figure(figsize=(20, 18))
fig.suptitle('📊 Female Literacy Rate — Exploratory Data Analysis', 
             fontsize=20, fontweight='bold', y=1.01)

# ── VIZ 1: Distribution of Female Literacy Rate ─────────────
ax1 = fig.add_subplot(2, 2, 1)
ax1.hist(df['Female_Literacy_Rate'], bins=30, color='orchid', edgecolor='white', linewidth=0.8)
ax1.axvline(df['Female_Literacy_Rate'].mean(), color='red',    linestyle='--', linewidth=2, label=f"Mean: {df['Female_Literacy_Rate'].mean():.1f}%")
ax1.axvline(df['Female_Literacy_Rate'].median(), color='blue', linestyle='--', linewidth=2, label=f"Median: {df['Female_Literacy_Rate'].median():.1f}%")
ax1.set_title('📈 Distribution of Female Literacy Rate', fontsize=14, fontweight='bold')
ax1.set_xlabel('Female Literacy Rate (%)')
ax1.set_ylabel('Frequency')
ax1.legend()

# ── VIZ 2: Literacy Rate by Region (Box Plot) ───────────────
ax2 = fig.add_subplot(2, 2, 2)
region_order = df.groupby('Region')['Female_Literacy_Rate'].median().sort_values(ascending=False).index
df.boxplot(column='Female_Literacy_Rate', by='Region', ax=ax2,
           patch_artist=True,
           boxprops=dict(facecolor='lightblue', color='navy'),
           medianprops=dict(color='red', linewidth=2))
ax2.set_title('🌍 Literacy Rate by Region', fontsize=14, fontweight='bold')
ax2.set_xlabel('Region')
ax2.set_ylabel('Female Literacy Rate (%)')
plt.sca(ax2)
plt.title('🌍 Literacy Rate by Region')

# ── VIZ 3: Correlation Heatmap ──────────────────────────────
ax3 = fig.add_subplot(2, 2, 3)
num_cols = df.select_dtypes(include=np.number).columns
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax3, annot=True, fmt='.2f',
            cmap='RdYlGn', linewidths=0.5, linecolor='white',
            vmin=-1, vmax=1, annot_kws={'size': 8})
ax3.set_title('🔥 Feature Correlation Heatmap', fontsize=14, fontweight='bold')

# ── VIZ 4: Scatter - GDP vs Literacy (colored by Region) ────
ax4 = fig.add_subplot(2, 2, 4)
colors_map = {'Asia': '#e74c3c', 'Africa': '#3498db', 'Europe': '#2ecc71',
              'Americas': '#f39c12', 'Oceania': '#9b59b6'}
for reg, grp in df.groupby('Region'):
    ax4.scatter(grp['GDP_Per_Capita'], grp['Female_Literacy_Rate'],
                label=reg, alpha=0.6, s=40, color=colors_map[reg])
ax4.set_title('💰 GDP per Capita vs Female Literacy Rate', fontsize=14, fontweight='bold')
ax4.set_xlabel('GDP Per Capita (USD)')
ax4.set_ylabel('Female Literacy Rate (%)')
ax4.legend(title='Region', fontsize=8)

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ EDA Visualizations complete!\n")

# ============================================================
# --- 4. DATA PREPROCESSING ---
# ============================================================

# One-hot encode Region
df_encoded = pd.get_dummies(df, columns=['Region'], drop_first=True)

X = df_encoded.drop('Female_Literacy_Rate', axis=1)
y = df_encoded['Female_Literacy_Rate']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"✅ Preprocessing done!")
print(f"   Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}\n")

# ============================================================
# --- 5. TRAIN 4 ML MODELS ---
# ============================================================

models = {
    '🔵 Linear Regression':         LinearRegression(),
    '🌲 Random Forest':              RandomForestRegressor(n_estimators=100, random_state=42),
    '⚡ Gradient Boosting':          GradientBoostingRegressor(n_estimators=100, random_state=42),
    '🔴 Support Vector Regression':  SVR(kernel='rbf', C=100, epsilon=0.1)
}

results = {}

print("=" * 60)
print("🤖 MODEL TRAINING & EVALUATION")
print("=" * 60)

for name, model in models.items():
    # SVR works better with scaled data; others use raw
    if 'SVR' in name or 'Support' in name:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    results[name] = {'RMSE': rmse, 'MAE': mae, 'R²': r2, 'predictions': y_pred}

    print(f"\n{name}")
    print(f"   R² Score : {r2:.4f}  ({r2*100:.2f}% variance explained)")
    print(f"   RMSE     : {rmse:.4f}")
    print(f"   MAE      : {mae:.4f}")

print("\n" + "=" * 60)

# ============================================================
# --- 6. MODEL COMPARISON VISUALIZATIONS ---
# ============================================================

fig2, axes = plt.subplots(2, 2, figsize=(18, 14))
fig2.suptitle('🤖 ML Model Performance Comparison', fontsize=18, fontweight='bold')

model_names_short = ['Linear\nRegression', 'Random\nForest', 'Gradient\nBoosting', 'SVR']
metrics = {
    'R² Score': [results[m]['R²']   for m in models],
    'RMSE':     [results[m]['RMSE'] for m in models],
    'MAE':      [results[m]['MAE']  for m in models]
}

colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

# ── Plot 1: R² Bar Chart ────────────────────────────────────
ax = axes[0, 0]
bars = ax.bar(model_names_short, metrics['R² Score'], color=colors, edgecolor='white', linewidth=1.5)
ax.set_title('R² Score (Higher = Better)', fontsize=13, fontweight='bold')
ax.set_ylabel('R² Score')
ax.set_ylim(0, 1.05)
for bar, val in zip(bars, metrics['R² Score']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

# ── Plot 2: RMSE Bar Chart ───────────────────────────────────
ax = axes[0, 1]
bars = ax.bar(model_names_short, metrics['RMSE'], color=colors, edgecolor='white', linewidth=1.5)
ax.set_title('RMSE (Lower = Better)', fontsize=13, fontweight='bold')
ax.set_ylabel('RMSE')
for bar, val in zip(bars, metrics['RMSE']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

# ── Plot 3: Actual vs Predicted (Best Model) ─────────────────
best_model_name = max(results, key=lambda m: results[m]['R²'])
best_preds = results[best_model_name]['predictions']
ax = axes[1, 0]
ax.scatter(y_test, best_preds, alpha=0.5, color='steelblue', s=40, label='Predictions')
lims = [min(y_test.min(), best_preds.min()) - 2, max(y_test.max(), best_preds.max()) + 2]
ax.plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
ax.set_title(f'Actual vs Predicted\n({best_model_name.split(" ", 1)[1]})', fontsize=13, fontweight='bold')
ax.set_xlabel('Actual Literacy Rate (%)')
ax.set_ylabel('Predicted Literacy Rate (%)')
ax.legend()

# ── Plot 4: Feature Importance (Random Forest) ───────────────
ax = axes[1, 1]
rf_model = [m for name, m in zip(models.keys(), models.values()) if 'Random' in name][0]
importances = rf_model.feature_importances_
feat_names  = X.columns
feat_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=True).tail(10)
ax.barh(feat_df['Feature'], feat_df['Importance'], color='mediumseagreen', edgecolor='white')
ax.set_title('🌲 Feature Importance (Random Forest)', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Model comparison visualizations complete!\n")

# ============================================================
# --- 7. SUMMARY TABLE ---
# ============================================================

summary_df = pd.DataFrame({
    'Model':    list(models.keys()),
    'R² Score': [f"{results[m]['R²']:.4f}"   for m in models],
    'RMSE':     [f"{results[m]['RMSE']:.4f}" for m in models],
    'MAE':      [f"{results[m]['MAE']:.4f}"  for m in models]
})

print("\n" + "=" * 65)
print("📊 FINAL MODEL SUMMARY")
print("=" * 65)
print(summary_df.to_string(index=False))
print("=" * 65)
print(f"\n🏆 Best Model: {best_model_name}")
print(f"   R² = {results[best_model_name]['R²']:.4f}  |  RMSE = {results[best_model_name]['RMSE']:.4f}")
print("\n✅ Project Complete! 🎉")