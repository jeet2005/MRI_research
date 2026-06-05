@echo off
REM Quick script to debug and train MRI classifier with all fixes applied

setlocal enabledelayedexpansion

REM Colors for output (if supported)
set "BLUE=[94m"
set "GREEN=[92m"
set "RED=[91m"
set "RESET=[0m"

echo.
echo ==============================================================================
echo   Brain MRI Classification - Debug and Training Pipeline
echo ==============================================================================
echo.

REM Step 1: Run debug script
echo %BLUE%[STEP 1] Running comprehensive pipeline validation...%RESET%
python scripts/debug_pipeline.py --train_root data/kaggle_brain_tumor_mri/Training --model efficientnet

if !ERRORLEVEL! neq 0 (
    echo %RED%ERROR: Debug script failed%RESET%
    pause
    exit /b 1
)

echo.
echo %GREEN%✓ Debug script passed!%RESET%
echo.

REM Step 2: Check if user wants to train
set /p TRAIN="Do you want to proceed with training? (y/n): "
if /i not "!TRAIN!"=="y" (
    echo Training skipped. You can run training manually with:
    echo.
    echo python scripts/train.py ^
    echo   --train_root data/kaggle_brain_tumor_mri/Training ^
    echo   --test_root data/kaggle_brain_tumor_mri/Testing ^
    echo   --model efficientnet ^
    echo   --epochs 40 ^
    echo   --output_dir models/efficientnet_run
    pause
    exit /b 0
)

echo.
echo %BLUE%[STEP 2] Starting training with class weights and fixes...%RESET%
python scripts/train.py ^
    --train_root data/kaggle_brain_tumor_mri/Training ^
    --test_root data/kaggle_brain_tumor_mri/Testing ^
    --model efficientnet ^
    --epochs 40 ^
    --output_dir models/efficientnet_run

if !ERRORLEVEL! neq 0 (
    echo %RED%ERROR: Training failed%RESET%
    pause
    exit /b 1
)

echo.
echo %GREEN%✓ Training completed successfully!%RESET%
echo.
echo Results saved to: models/efficientnet_run/
echo   - best_model.h5
echo   - confusion_matrix.png
echo   - roc_multiclass.png
echo   - classification_report.json
echo.
echo Sample batch visualization: outputs/sanity_check_batch.png
echo.

pause
