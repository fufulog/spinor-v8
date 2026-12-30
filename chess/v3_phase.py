"""Build distinct untrained phase engines, or play paired matches."""
import sys,pathlib,subprocess,os,tempfile
from v3_build import H,FLAGS,BASE,SEARCH
import v3_play
def build(folder):
    folder=folder.resolve()
    if not (folder/'position.o').exists():
        subprocess.run([sys.executable,'-B',str(H/'v3_build.py'),str(folder),'--objects-only'],check=True)
    dest=folder/'phase'
    dest.mkdir(exist_ok=False)
    for source,exe,objs in [('v3_depth','v3_depth',BASE),('v3_bridge','v3_search',BASE+SEARCH)]:
        # Only the static call is routed to the new header. No source gets overwritten.
        body=(H/(source+'.cpp')).read_text().replace('"v3_field.h"','"v3_phase.h"').replace('Vacancy::','Phase::')
        if source=='v3_bridge':body=body.replace('):2;','):5;')
        subprocess.run(['g++',*FLAGS,'-I',str(H),'-Wl,--gc-sections','-x','c++','-','-x','none',*[str(folder/(s.split('/')[-1]+'.o')) for s in objs],'-o',str(dest/exe)],input=body,text=True,check=True)
    print('Build ready',dest)
v3_play.FIXED['phase3']=5
v3_play.SEARCH['phase-search']=5
if __name__=='__main__':
    if sys.argv[1]=='build':build(pathlib.Path(sys.argv[2]))
    else:v3_play.main()
