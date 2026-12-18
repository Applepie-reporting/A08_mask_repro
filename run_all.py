from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for step in ("mask_layout","mask_holes","mask_scene","mask_run","mask_eval","mask_figures",
             "equal_radius","equal_test","equal_report"):
    print("Running",step,flush=True)
    subprocess.run([sys.executable,"-u",str(root/"scripts"/(step+".py"))],cwd=root,check=True)
