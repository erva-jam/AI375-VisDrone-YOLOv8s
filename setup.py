"""Local ThinkPad environment setup. No activation or admin rights needed."""
from pathlib import Path
import subprocess
import os
import sys
import venv
root = Path(__file__).resolve().parent
os.chdir(root)
if sys.version_info < (3, 10):
    raise SystemExit("Use Python 3.12 for this project.")
env = root / ".venv"
venv.EnvBuilder(with_pip=True).create(env)
exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
for args in [["-m","pip","install","--upgrade","pip"],["-m","pip","install","-r","requirements.txt"],["scripts/preflight.py"]]:
    subprocess.run([str(exe),*args],check=True)
print("ThinkPad setup complete.")
