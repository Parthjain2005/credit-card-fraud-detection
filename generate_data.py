import pandas as pd
import numpy as np

# Set the number of transactions
n_transactions = 10000

# Generate random data
data = {
    'Time': np.random.randint(0, 86400, n_transactions),
    'V1': np.random.normal(0, 1, n_transactions),
    'V2': np.random.normal(0, 1, n_transactions),
    'V3': np.random.normal(0, 1, n_transactions),
    'V4': np.random.normal(0, 1, n_transactions),
    'V5': np.random.normal(0, 1, n_transactions),
    'Amount': np.random.uniform(1, 1000, n_transactions),
    'Class': np.random.choice([0, 1], n_transactions, p=[0.99, 0.01])
}

# Create a DataFrame
df = pd.DataFrame(data)

# Save the DataFrame to a CSV file
df.to_csv('creditcard.csv', index=False)

print("Synthetic dataset created successfully.")
