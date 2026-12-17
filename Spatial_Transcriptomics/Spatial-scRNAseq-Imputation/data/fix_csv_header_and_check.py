import pandas as pd
import os

print("Starting header fix and validation...")

# Step 1: Input file path (original TSV-format file)
csv_path = r"C:\Users\xxuxx\OneDrive\Desktop\Cross-organ-meristem-SC\Resolve_impute\Step3_CombineAllSection_Recognize_cluster_Imputation\step-4_build_websites\Maize_all_sections_website\data\filtered_countmatrix_V3ID.csv"

print(f"Reading original file:\n{csv_path}")

try:
    # Step 2: Read with tab separator
    df = pd.read_csv(csv_path, sep='\t')
    print("Original TSV loaded successfully.")

    # Step 3: Rename gene column if needed
    if df.columns[0] != "Gene":
        old_name = df.columns[0]
        df = df.rename(columns={old_name: "Gene"})
        print(f"Renamed first column from '{old_name}' to 'Gene'")
    else:
        print("First column is already named 'Gene'")

    # Step 4: Save final cleaned CSV
    output_path = csv_path.replace(".csv", "_final.csv")
    df.to_csv(output_path, index=False)
    print(f"✔ Final cleaned CSV saved to:\n{output_path}")

    # Step 5: Print structure for verification
    print("\n--- File Summary ---")
    print("Shape:", df.shape)
    print("First 5 column headers:", df.columns[:5].tolist())
    print("\nFirst 3 rows:")
    print(df.head(3))

except Exception as e:
    print("Error while processing the file:")
    print(e)
