import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("train.csv")

# date sütununu tarih formatına çevir
df["date"] = pd.to_datetime(df["date"])
# Tarihten yeni özellikler oluştur
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["dayofweek"] = df["date"].dt.dayofweek

# Veriyi mağaza, ürün ve tarihe göre sırala
df = df.sort_values(["store", "item", "date"])

# Geçmiş satış değerlerini oluştur
df["sales_lag_1"] = df.groupby(["store", "item"])["sales"].shift(1)
df["sales_lag_7"] = df.groupby(["store", "item"])["sales"].shift(7)
df["sales_lag_14"] = df.groupby(["store", "item"])["sales"].shift(14)
df["sales_lag_28"] = df.groupby(["store", "item"])["sales"].shift(28)

# Hareketli satış ortalamaları
df["rolling_mean_7"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)
df["rolling_mean_28"] = (
    df.groupby(["store", "item"])["sales"]
    .transform(lambda x: x.shift(1).rolling(28).mean())
)

df = df.dropna().reset_index(drop=True)

print("\nTemizleme sonrası boyut:")
print(df.shape)
print("\nEksik değer sayıları:")
print(df.isnull().sum())

print("\nİlk tarih:", df["date"].min())
print("Son tarih:", df["date"].max())

validation_start = "2017-10-01"

train_df = df[df["date"] < validation_start].copy()
val_df = df[df["date"] >= validation_start].copy()

print("\nTrain boyutu:", train_df.shape)
print("Validation boyutu:", val_df.shape)

print("\nTrain tarih aralığı:")
print(train_df["date"].min(), "-", train_df["date"].max())

print("\nValidation tarih aralığı:")
print(val_df["date"].min(), "-", val_df["date"].max())

Q1 = df["sales"].quantile(0.25)
Q3 = df["sales"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
print("\nIQR:")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

outliers = df[
    (df["sales"] < lower_bound) |
    (df["sales"] > upper_bound)
]

outliers

print("Outlier sayısı:", len(outliers))

print("Outlier yüzdesi:",
      len(outliers) / len(df) * 100)

#Z-score yöntemi
print("\nZ-score:")
mean_sales = df["sales"].mean()
std_sales = df["sales"].std()

z_scores = (df["sales"] - mean_sales) / std_sales

z_outliers = df[z_scores.abs() > 3]

print("Outlier sayısı:", len(z_outliers))

plt.figure(figsize=(14, 6))

sns.boxplot(data=df, x="store", y="sales")

plt.title("Sales Distribution by Store")
plt.xlabel("Store")
plt.ylabel("Daily Sales")

plt.show()