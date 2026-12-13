import os,sys
from pathlib import Path
if __name__=='__main__':
    path=Path(sys.argv[1]);pid=os.getpid()
    start=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    path.write_text(f'{pid} {start}\n')
    os.execvp(sys.argv[2],sys.argv[2:])
