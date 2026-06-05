#!/usr/bin/env python
"""
Quick-start validation and training script.
Runs comprehensive diagnostics and then trains the model.

Usage:
  python run_quick_start.py
"""
import os
import sys
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

def print_header(text):
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def print_step(num, text):
    print(f"[STEP {num}] {text}")

def run_command(cmd, description=""):
    if description:
        print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0

def main():
    print_header("🧠 BRAIN MRI CLASSIFICATION - QUICK START")
    
    print("""
This script will:
  1. ✓ Run comprehensive pipeline diagnostics
  2. ✓ Validate data loading and preprocessing
  3. ✓ Check class balance and model architecture
  4. ✓ Train with all fixes applied
  5. ✓ Generate results and visualizations

REQUIREMENTS:
  - TensorFlow installed
  - Kaggle dataset in: data/kaggle_brain_tumor_mri/Training
  - Valid test set in: data/kaggle_brain_tumor_mri/Testing
    """)
    
    input("Press Enter to continue...")
    
    # Step 1: Debug
    print_step(1, "Running pipeline diagnostics...")
    train_root = "data/kaggle_brain_tumor_mri/Training"
    
    if not os.path.exists(train_root):
        print(f"❌ ERROR: Training data not found at {train_root}")
        print("Please download dataset first:")
        print("  python scripts/download_kaggle.py --dataset masoudnickparvar/brain-tumor-mri-dataset")
        sys.exit(1)
    
    debug_ok = run_command(
        [sys.executable, "scripts/debug_pipeline.py", 
         "--train_root", train_root, 
         "--model", "efficientnet"],
        "Comprehensive pipeline validation"
    )
    
    if not debug_ok:
        print("❌ Debug script failed!")
        sys.exit(1)
    
    print("✅ Pipeline diagnostics passed!")
    
    # Step 2: Ask to continue
    response = input("\n[STEP 2] Do you want to proceed with training? (yes/no): ").strip().lower()
    if response != "yes":
        print("Training skipped. You can run manually later.")
        sys.exit(0)
    
    # Step 3: Train
    print_step(3, "Starting training with class weights and all fixes...")
    
    test_root = "data/kaggle_brain_tumor_mri/Testing"
    if not os.path.exists(test_root):
        print(f"⚠️  WARNING: Test data not found at {test_root}")
        test_root = None
    
    train_cmd = [
        sys.executable, "scripts/train.py",
        "--train_root", train_root,
        "--model", "efficientnet",
        "--epochs", "40",
        "--batch_size", "32",
        "--output_dir", "models/efficientnet_run"
    ]
    
    if test_root:
        train_cmd.extend(["--test_root", test_root])
    
    train_ok = run_command(train_cmd, "Training with EfficientNet")
    
    if not train_ok:
        print("❌ Training failed!")
        sys.exit(1)
    
    # Step 4: Results
    print_header("✅ TRAINING COMPLETE!")
    
    print("""
RESULTS SAVED TO:
  ✓ models/efficientnet_run/best_model.h5
  ✓ models/efficientnet_run/confusion_matrix.png
  ✓ models/efficientnet_run/roc_multiclass.png
  ✓ models/efficientnet_run/classification_report.json
  ✓ outputs/sanity_check_batch.png

NEXT STEPS:
  1. Check confusion matrix - should be BALANCED (not all meningioma)
  2. Run explainability validation:
     python scripts/validate_explainability.py \\
       --heat_dir outputs/gradcam_run \\
       --mask_dir data/figshare_prepared/masks \\
       --out_dir outputs/validation
  
  3. Generate report:
     python scripts/generate_report.py \\
       --history models/efficientnet_run/history.json \\
       --gradcam outputs/gradcam_run \\
       --validation outputs/validation \\
       --out_dir outputs/report

📚 DOCUMENTATION:
  - Detailed fixes: docs/PIPELINE_FIXES.md
  - Complete summary: docs/COMPLETE_FIX_SUMMARY.md
  - Code comparisons: docs/BEFORE_AFTER_COMPARISON.md
    """)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Script interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
