import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

df= pd.read_csv(r"E:\assigment\healthcare-dataset-stroke-data.csv")
print(df.head(5))
df.info()
print(df.describe())

print(df.columns)
plt.figure(figsize=(6,4))
sns.countplot(data=df,x="stroke")
plt.title('Stroke Class Distribution')
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.countplot(data=df , x="gender", hue="stroke",ax=axes[0])
axes[0].set_title("gender")
sns.countplot(data=df,x="work_type",hue="stroke",ax=axes[1])
axes[1].set_title("work type")
sns.countplot(data=df,x="smoking_status",hue="stroke",ax=axes[2])
axes[2].set_title("smoking statu")
plt.tight_layout()
plt.show()
df = df[df['gender'] != 'Other'].copy()
df['gender'].value_counts()
print(type(df))
fig , axes =plt.subplots(1,3, figsize=(18,5 ))
sns.histplot(data=df,x="age",kde=True, ax=axes[0])
axes[0].set_title("Age")
sns.histplot(data=df,x="avg_glucose_level",kde=True, ax=axes[1])
axes[1].set_title("glucose level")
sns.histplot(data=df,x="bmi",kde=True, ax=axes[2])
axes[2].set_title("bmi")
plt.tight_layout()
plt.show()

features = [
    'age',
    'hypertension',
    'heart_disease',
    'avg_glucose_level',
    'bmi',
    'stroke'
]
corr =df[features].corr()
plt.figure(figsize=(10,7))
sns.heatmap(corr,annot=True,
             cmap='coolwarm',
    fmt='.2f')
plt.show()
#print(df.isnull().sum())
df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
df["bmi"]=df["bmi"].fillna(df["bmi"].median())
df['bmi'] = df['bmi'].astype(float)
print(df.isnull().sum())
print(df.duplicated().sum())
df =df.drop("id",axis=1)
plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="avg_glucose_level")

plt.show()
df.reset_index(drop=True,inplace=True)

categorical = [
    'gender',
    'work_type',
    'smoking_status',
    'ever_married',
    'Residence_type'
]
df =pd.get_dummies(
    df,
    columns=categorical,
    dtype=int
)
print(df.head())
print(df.columns)
print(df.dtypes)

x = df.drop("stroke",axis=1)
y = df["stroke"]
X_train, X_test, y_train, y_test = train_test_split(
x,
y,
random_state=24
,test_size=.2,
stratify=y

)
numeric_cols = ['age', 'avg_glucose_level', 'bmi']
X_train=X_train.copy()
X_test = X_test.copy()

scaler = StandardScaler()
X_train[numeric_cols]= scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
print(X_train[numeric_cols].describe())
print(X_test[numeric_cols].describe())
print(y_train.value_counts())
sns.countplot(x=y_train)
plt.title("Stroke Distribution Before Balancing")
plt.show()
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)
print(y_train_resampled.value_counts())
high_risk_patient = pd.DataFrame(
    0,
    index=[0],
    columns=X_train.columns
)

# Numerical features
high_risk_patient['age'] = 75
high_risk_patient['hypertension'] = 1
high_risk_patient['heart_disease'] = 1
high_risk_patient['avg_glucose_level'] = 200
high_risk_patient['bmi'] = 30

# Categorical features (One-Hot Encoding)
high_risk_patient['gender_Male'] = 1
high_risk_patient['ever_married_Yes'] = 1
high_risk_patient['work_type_Private'] = 1
high_risk_patient['Residence_type_Urban'] = 1
high_risk_patient['smoking_status_formerly smoked'] = 1

# Apply the same scaler used during training
high_risk_patient[numeric_cols] = scaler.transform(
    high_risk_patient[numeric_cols]
)

# Train the model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train_resampled, y_train_resampled)

# Make prediction
prediction = model.predict(high_risk_patient)

if prediction[0] == 1:
    print("Prediction: Stroke")
else:
    print("Prediction: No Stroke")