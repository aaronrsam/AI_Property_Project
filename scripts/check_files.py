import pandas as pd
import os

RAW = "data/raw"

for file in os.listdir(RAW):
    if file.endswith(".csv"):
        path = os.path.join(RAW, file)

        print("\n==============================")
        print("FILE:", file)
        print("==============================")

        df = pd.read_csv(path, low_memory=False)

        print("Shape:", df.shape)

        print("\nCOLUMNS:")
        for col in df.columns:
            print("-", col)