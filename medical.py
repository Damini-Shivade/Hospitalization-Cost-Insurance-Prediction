import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("/content/insurance.csv")

print(df.columns)
print('\n')
print(df.head(5))
print('\n')
df.info()
print('\n')
print(df.isnull().sum())
print('\n')
df = df.drop_duplicates()
print('\n')
print(df.duplicated().sum())
print('\n')

df['sex'] = df['sex'].map({
    'male' : 0,
    'female' : 1,
})

df['smoker'] = df['smoker'].map({
    'no' : 0,
    'yes' : 1
})

print(df[['sex','smoker']])

df = pd.get_dummies(df, columns=['region'], dtype=int)

print(df)

model = DecisionTreeRegressor(random_state=42)

X = df.drop('charges', axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

print(y_pred[:5])

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2 Score:", r2_score(y_test, y_pred))

y_train_pred = model.predict(X_train)

print("Training R2:", r2_score(y_train, y_train_pred))
print("Testing R2:", r2_score(y_test, y_pred))