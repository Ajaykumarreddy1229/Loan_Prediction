#import libraries 
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.preprocessing import LabelEncoder

#load dataset 
data =pd.read_csv("C:\\Users\\Lenovo\\Downloads\\loan_default_prediction.csv")

#explore dataset
print("First 5 rows:\n",data.head())
print("\nDataset Info:\n")
print(data.info())

#encode categorical columns like employment_status
le =LabelEncoder()
data['employment_status'] = le.fit_transform(data['employment_status'])

#select features (X) and target (y)

X=data[['income','loan_amount','employment_status']]
Y=data['default']
#split into train and test sets 


X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

#train logistic regression model 

model=LogisticRegression()
model.fit(X_train,Y_train)

Y_pred=model.predict(X_test)


#evaluate model

print("\nAccuracy:",accuracy_score(Y_test,Y_pred))
print("\nCofusion Matrix:\n",confusion_matrix(Y_test,Y_pred))
print("\nClassification Report:\n",classification_reportlas(Y_test,Y_PRED))