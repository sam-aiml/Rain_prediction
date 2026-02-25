import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle

df = pd.read_csv("data/rain_data.csv")

X = df.drop("Rain", axis=1)
y = df["Rain"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_model = LogisticRegression()
knn_model = KNeighborsClassifier(n_neighbors=3)
svm_model = SVC()

log_model.fit(X_train, y_train)
knn_model.fit(X_train, y_train)
svm_model.fit(X_train, y_train)

log_acc = accuracy_score(y_test, log_model.predict(X_test))
knn_acc = accuracy_score(y_test, knn_model.predict(X_test))
svm_acc = accuracy_score(y_test, svm_model.predict(X_test))

print("Logistic Regression Accuracy:", log_acc)
print("KNN Accuracy:", knn_acc)
print("SVM Accuracy:", svm_acc)

pickle.dump(log_model, open("log_model.pkl", "wb"))
pickle.dump(knn_model, open("knn_model.pkl", "wb"))
pickle.dump(svm_model, open("svm_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
