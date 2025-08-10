import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("../data/parkinsons.data")

# Drop the 'name' column as it's not useful for analysis
df = df.drop("name", axis=1)

# Set up the plotting style
plt.style.use("default")
sns.set_palette("husl")

# Create a figure with multiple subplots for EDA
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Distribution of target variable
axes[0, 0].pie(df["status"].value_counts(), labels=["Healthy", "Parkinson's"], autopct="%1.1f%%", startangle=90)
axes[0, 0].set_title("Distribution of Target Variable (Status)")

# 2. Correlation heatmap of top features
# Select a subset of features for better visualization
features_subset = ["MDVP:Fo(Hz)", "MDVP:Jitter(%)", "MDVP:Shimmer", "NHR", "HNR", "RPDE", "DFA", "PPE", "status"]
correlation_matrix = df[features_subset].corr()
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", center=0, ax=axes[0, 1])
axes[0, 1].set_title("Correlation Heatmap (Selected Features)")

# 3. Box plot for a key feature
sns.boxplot(data=df, x="status", y="MDVP:Fo(Hz)", ax=axes[1, 0])
axes[1, 0].set_title("Fundamental Frequency by Status")
axes[1, 0].set_xlabel("Status (0=Healthy, 1=Parkinson's)")

# 4. Distribution of a key feature
axes[1, 1].hist(df[df["status"]==0]["PPE"], alpha=0.7, label="Healthy", bins=20)
axes[1, 1].hist(df[df["status"]==1]["PPE"], alpha=0.7, label="Parkinson's", bins=20)
axes[1, 1].set_title("Distribution of PPE by Status")
axes[1, 1].set_xlabel("PPE")
axes[1, 1].set_ylabel("Frequency")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=300, bbox_inches="tight")
plt.show()

# Print summary statistics
print("Dataset Summary:")
print(f"Total samples: {len(df)}")
print(f"Healthy samples: {len(df[df['status']==0])}")
print(f"Parkinson's samples: {len(df[df['status']==1])}")
print(f"Features: {len(df.columns)-1}")  # Excluding 'status'

print("\nTop 5 features with highest correlation to status:")
correlations = df.corr()["status"].abs().sort_values(ascending=False)
print(correlations[1:6])  # Exclude status itself

print("\nEDA plots saved as eda_plots.png")

