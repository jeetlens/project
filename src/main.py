# =======================================
#   MAIN PIPELINE EXECUTION
# =======================================
# import sys
# import os

# # Add the actual project root to Python's module search path
# project_root = r"C:\Users\jeetr\Desktop\Project\final-year-project"
# if project_root not in sys.path:
#     sys.path.append(project_root)

import pandas as pd
from model_training import ModelTrainer

df = pd.read_csv(r"C:\Users\jeetr\Desktop\Project\final-year-project\dataset\Combined Data.csv")

trainer = ModelTrainer(df)

trainer.prepare_data()
trainer.cross_validate_models()
trainer.train_final()

results = trainer.evaluate()

print("\nFinal Test F1-macro:", results['f1_macro'])
print("\nClassification Report:")
print(results['report'])

trainer.save_model(path="saved_models/")
