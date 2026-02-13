import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Carregando Dados....")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df  = pd.read_csv(url, sep=';')

df['quality'] =[ 1 if x >= 7 else 0 for x in df['quality']]

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot = True, fmt=".2f", cmap='coolwarm')
plt.title("Quais caracteristicas afetam a qualidade do vinho?")
plt.show()

X = df.drop('quality', axis=1)
y = df['quality']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Treinando o modelo Random Forest...")
modelo = RandomForestClassifier(n_estimators=100)
modelo.fit(x_train,y_train)

previsoes = modelo.predict(x_test)
acuracia = accuracy_score(y_test, previsoes)

print('-' *30)
print(f"Acuracia do modelo: {acuracia * 100:.2f}%")
print("Isso significa que a IA acertou a qualidade em " + str(round(acuracia *100)) + "% dos vinhos.")