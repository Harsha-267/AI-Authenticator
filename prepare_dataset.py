import splitfolders
import os

# Ensure your original dataset exists before running
if not os.path.exists("My_Dataset"):
    print("Error: Please create a folder named 'My_Dataset' with 'Real' and 'Fake' subfolders.")
else:
    print("Splitting dataset...")
    # This creates a new folder called 'Final_Training_Dataset'
    splitfolders.ratio(
        "My_Dataset", 
        output="Final_Training_Dataset", 
        seed=42, 
        ratio=(0.70, 0.15, 0.15), # 70% Train, 15% Val, 15% Test
        group_prefix=None
    )
    print("Success! Dataset is ready in 'Final_Training_Dataset'.")