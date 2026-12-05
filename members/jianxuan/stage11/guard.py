import os,signal,subprocess,sys,time
from members.jianxuan.stage10.guard_cv import production_busy
def run(module):
    while production_busy(): time.sleep(1)
    env=os.environ.copy()
    env.update(dict.fromkeys(["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"],"1"))
    child=subprocess.Popen([sys.executable,"-u","-m","members.jianxuan.stage11."+module],env=env,start_new_session=True)
    paused=False
    try:
        while child.poll() is None:
            busy=production_busy()
            if busy!=paused:
                os.killpg(child.pid,signal.SIGSTOP if busy else signal.SIGCONT)
                paused=busy
            time.sleep(1)
        return child.returncode
    finally:
        if child.poll() is None: os.killpg(child.pid,signal.SIGKILL)
if __name__=="__main__": sys.exit(run(sys.argv[1]))
