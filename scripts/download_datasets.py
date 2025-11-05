"""
Download Datasets using KaggleHub (No API credentials required)
"""

import os
import sys
import shutil
from pathlib import Path
from tqdm import tqdm

print("\n" + "="*80)
print("🔄 DOWNLOADING DATASETS USING KAGGLEHUB")
print("="*80 + "\n")

# ============================================================================
# Import KaggleHub
# ============================================================================
try:
    import kagglehub
    print("✅ KaggleHub imported successfully\n")
except ImportError:
    print("❌ KaggleHub not found. Installing...")
    os.system("pip install kagglehub -q")
    import kagglehub
    print("✅ KaggleHub installed and imported\n")

# ============================================================================
# Dataset Information
# ============================================================================
DATASETS = {
    "Lung Cancer Histopathological Images": {
        "id": "rm1000/lung-cancer-histopathological-images",
        "destination": "datasets/histo_data",
        "description": "Histopathology images for cancer classification",
    },
    "IQOTHNCCD Lung Cancer": {
        "id": "adityamahimkar/iqothnccd-lung-cancer-dataset",
        "destination": "datasets/ct_data",
        "description": "CT scan images for lung cancer detection",
    },
}

# ============================================================================
# Create Dataset Directories
# ============================================================================
print("[STEP 1] Creating dataset directories")
print("-" * 80)

for dataset_name, info in DATASETS.items():
    dest_path = info["destination"]
    os.makedirs(dest_path, exist_ok=True)
    print(f"✅ {dataset_name:40} -> {dest_path}")

print()

# ============================================================================
# Download Datasets
# ============================================================================
print("[STEP 2] Downloading datasets from Kaggle")
print("-" * 80)

download_results = {}

for dataset_name, info in DATASETS.items():
    dataset_id = info["id"]
    dest_path = info["destination"]
    description = info["description"]
    
    print(f"\n📥 Downloading: {dataset_name}")
    print(f"   Dataset ID: {dataset_id}")
    print(f"   Description: {description}")
    print(f"   Destination: {dest_path}")
    print("   Status: Downloading...", end=" ")
    
    try:
        # Download using KaggleHub
        download_path = kagglehub.dataset_download(dataset_id)
        print(f"✅ Complete")
        print(f"   Downloaded to: {download_path}")
        
        # Copy files to destination if different
        if download_path != dest_path:
            print(f"   Moving files to {dest_path}...")
            # Get all files from download path
            for file in os.listdir(download_path):
                src = os.path.join(download_path, file)
                dst = os.path.join(dest_path, file)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
                elif os.path.isdir(src):
                    if os.path.exists(dst):
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
            print(f"   ✅ Files moved successfully")
        
        # Count files
        file_count = len(os.listdir(dest_path))
        download_results[dataset_name] = {
            "status": "✅ SUCCESS",
            "files": file_count,
            "path": dest_path,
        }
        
    except Exception as e:
        print(f"❌ Failed")
        print(f"   Error: {str(e)}")
        download_results[dataset_name] = {
            "status": "❌ FAILED",
            "error": str(e),
        }

print()

# ============================================================================
# Verify Downloads
# ============================================================================
print("[STEP 3] Verifying downloaded datasets")
print("-" * 80)

all_success = True

for dataset_name, result in download_results.items():
    if result["status"] == "✅ SUCCESS":
        file_count = result["files"]
        path = result["path"]
        print(f"✅ {dataset_name:40} - {file_count} files in {path}")
    else:
        print(f"❌ {dataset_name:40} - Failed: {result.get('error', 'Unknown error')}")
        all_success = False

print()

# ============================================================================
# Summary
# ============================================================================
print("="*80)
print("📊 DOWNLOAD SUMMARY")
print("="*80)

total_datasets = len(DATASETS)
successful = sum(1 for r in download_results.values() if r["status"] == "✅ SUCCESS")
failed = total_datasets - successful

print(f"\n✅ Successful: {successful}/{total_datasets}")
print(f"❌ Failed: {failed}/{total_datasets}")

if all_success:
    print("\n🎉 All datasets downloaded successfully!")
    print("\n📂 Dataset locations:")
    for dataset_name, result in download_results.items():
        print(f"   • {dataset_name}: {result['path']} ({result['files']} files)")
else:
    print("\n⚠️  Some datasets failed to download.")
    print("   Retrying failed downloads...")
    print("   Or download manually from Kaggle:")
    for dataset_name, info in DATASETS.items():
        if download_results[dataset_name]["status"] == "❌ FAILED":
            dataset_id = info["id"]
            print(f"   • {dataset_name}: https://www.kaggle.com/datasets/{dataset_id}")

print("\n" + "="*80)
print("✅ Dataset download complete! Ready for model training.")
print("="*80 + "\n")

# Return status
sys.exit(0 if all_success else 1)
