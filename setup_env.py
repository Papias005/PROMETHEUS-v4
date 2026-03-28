import sys
import os
from dotenv import load_dotenv

# 1. Dynamically locate and load the .env file from the project root
# If this file is in PROMETHEUS_v4/setup_env.py, the root is the parent directory
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env_path = os.path.join(_PROJECT_ROOT, '.env')
load_dotenv(dotenv_path=env_path)

# 2. Add subdirectories to path so scripts can find each other
_BASE = os.path.join(_PROJECT_ROOT, "PROMETHEUS_v4")
sys.path.append(os.path.join(_BASE, "core"))
sys.path.append(os.path.join(_BASE, "config"))
sys.path.append(os.path.join(_BASE, "data"))
