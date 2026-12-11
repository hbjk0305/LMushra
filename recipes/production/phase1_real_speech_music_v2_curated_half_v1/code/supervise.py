"""Watch only this release's workers. Recover transient runtime exits; stop on validation failures."""
from pilot_io import *
import subprocess
import sqlite3
def run(*args):
 return subprocess.run(args,capture_output=True,text=True)
def session(name):
 return run('tmux','has-session','-t','='+name).returncode==0
def gpu_available():
 p=run('nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader')
 m=run('nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits')
 return p.returncode==m.returncode==0 and not p.stdout.strip() and int(m.stdout)>90000
def main():
 teacher_attempts=0;pipeline_attempts=0
 while True:
  if (W/'release/SHA256SUMS').exists():print('Publication complete',flush=True);return
  teachers=session('dm-curatedhalf-teacher')
  pipeline=any(session(x) for x in ('dm-curatedhalf-upgrade','dm-curatedhalf-recovery'))
  if not pipeline:
   log=W/'logs/population.log'
   with log.open('rb') as f:
    f.seek(max(0,log.stat().st_size-4000));tail=f.read().decode(errors='replace')
   marker=tail.rfind('Traceback')
   error=tail[marker:] if marker>=0 else tail[-800:]
   transient=any(x in error for x in ['database is locked','OSError: [Errno 116]','Input/output error','Connection reset by peer','Killed '])
   if not transient or pipeline_attempts>=2:
    save(W/'reports/supervisor_stop.json',dict(reason='pipeline ended before publication; inspect last error',tail=error[-1000:],at=time.time()))
    (W/'work/STOP').touch()
    print('Publication withheld',flush=True);return
   proc=run('tmux','new-session','-d','-c',str(W),'-s','dm-curatedhalf-recovery','bash code/release.sh >> logs/population.log 2>&1')
   if proc.returncode:raise RuntimeError(proc.stderr)
   pipeline_attempts+=1
  if not teachers and not (W/'work/STOP').exists():
   if teacher_attempts>=2:
    save(W/'reports/supervisor_stop.json',dict(reason='teacher restart limit',at=time.time()));return
   if gpu_available():
    proc=run('tmux','new-session','-d','-c',str(W),'-s','dm-curatedhalf-teacher','bash code/teacher.sh >> logs/teacher.log 2>&1')
    if proc.returncode:raise RuntimeError(proc.stderr)
    teacher_attempts+=1
  time.sleep(45)
if __name__=='__main__':main()
