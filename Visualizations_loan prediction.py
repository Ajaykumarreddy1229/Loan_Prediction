import pandas as pd
# loading the data
data = pd.read_csv("c:\\Users\\Lenovo\\Downloads\\loan_default_prediction.csv")

import matplotlib.pyplot as plt
import seaborn as sns

# visualize income distribution
plt.figure(figsize=(8,5))
sns.histplot(data['income'], bins=30, kde=True)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Count")
plt.show()

# loan amount distribution
plt.figure(figsize=(8,5))
sns.histplot(data['loan_amount'], bins=30, kde=True, color='orange')
plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Count")
plt.show()

# employment status count
plt.figure(figsize=(8,5))
sns.countplot(x='employment_status', data=data, palette='Set1')
plt.title("Employment Status Count")
plt.xlabel("Employment Status")
plt.ylabel("Count")
plt.show()

# loan default count
plt.figure(figsize=(8,5))
sns.countplot(x='default', data=data, palette='Set2')
plt.title("Loan Default Count")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

