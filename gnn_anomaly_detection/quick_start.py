#!/usr/bin/env python3
"""
Quick start script for the GNN Anomaly Detection Pipeline.
This script provides an easy way to get started with the pipeline.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n🚀 {description}")
    print("-" * 40)
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        if result.stdout:
            print("Output:", result.stdout[-200:])  # Show last 200 chars
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Quick start main function"""
    print("🎯 GNN Anomaly Detection - Quick Start")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("src").exists():
        print("❌ Please run this script from the gnn_anomaly_detection directory")
        print("   Current directory should contain 'src' folder")
        return False
    
    print("📋 Quick Start Options:")
    print("1. Test installation")
    print("2. Run complete pipeline")
    print("3. Run preprocessing only")
    print("4. Show help")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == "1":
        print("\n🧪 Running installation test...")
        return run_command("python test_installation.py", "Installation Test")
    
    elif choice == "2":
        print("\n🚀 Running complete pipeline...")
        print("This will run all steps: preprocessing -> STGNN -> contrastive -> clustering -> fusion")
        confirm = input("Continue? (y/N): ").strip().lower()
        if confirm == 'y':
            return run_command("python main.py", "Complete Pipeline")
        else:
            print("Cancelled.")
            return True
    
    elif choice == "3":
        print("\n🔧 Running preprocessing only...")
        return run_command("python src/preprocess.py", "Preprocessing")
    
    elif choice == "4":
        print("\n📖 Help Information:")
        print("=" * 30)
        print("This pipeline implements:")
        print("• B1: Time-series feature engineering")
        print("• B2: Context vectors for contrastive learning")
        print("• STGNN: Graph-based anomaly detection")
        print("• Score fusion: Combines multiple approaches")
        print("\nFor detailed usage, see USAGE.md")
        print("\nRequired data structure:")
        print("data/cert1/")
        print("├── device.csv")
        print("├── http.csv")
        print("├── logon.csv")
        print("└── LDAP/")
        print("    ├── 2009-12.csv")
        print("    └── ...")
        return True
    
    else:
        print("❌ Invalid choice. Please enter 1, 2, 3, or 4.")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Quick start completed successfully!")
    else:
        print("\n⚠️ Quick start encountered issues. Check the error messages above.")
    sys.exit(0 if success else 1)


