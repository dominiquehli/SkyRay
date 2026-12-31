"""Inspect verbose Release build logs, CUDA include paths, PTX and linked observers."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from profile_plan import binaries, programs
from checks import need, digest
from plan import write


def inspect(root, make_log, cmake_log, assertions):
    arch=os.environ.get('CUDA_ARCH','89')
    compute=os.environ.get('SKYRAY_COMPUTE','75')
    logs={name:path.read_text().replace('\\\n',' ') for name,path in [('make',make_log),('cmake',cmake_log)]}
    extra=assertions.read_text().replace('\\\n',' ')
    for target in ('skyalign','skyalign-improved'):
        need(any(line.endswith('/'+target+'"') and '-D_GLIBCXX_ASSERTIONS' in line and '-DNDEBUG' in line
                 for line in extra.splitlines()),'Missing checked build for '+target)
    stages=[]
    for tool,log in logs.items():
        build=root/('profiles-'+tool) if (root/('profiles-'+tool)).is_dir() else root/tool
        entries=binaries(build)
        write(build/'binaries.csv',entries)
        for profile in ('timing','diagnostic'):
            native=build/profile/'native'
            flag='-DSKYRAY_'+profile.upper()
            lines=[line for line in log.splitlines() if flag in line and ' -o ' in line]
            need(lines and any('-fopenmp' in line for line in lines), profile+' OpenMP')
            need(all('-O3' in s and '-DNDEBUG' in s and '-std=c++17' in s for s in lines),
                 'Release flags '+str([s[:180] for s in lines if not all(v in s for v in ('-O3','-DNDEBUG','-std=c++17'))][:2]))
            need(not any(any(x in line for x in ('-ffast-math','--use_fast_math','-Ofast','-D_GLIBCXX_ASSERTIONS'))
                         for line in lines),'Unmatched flags')
            need(any('-ffp-contract=off' in s for s in lines),'Floating point settings')
            if profile=='timing':
                need(not any('SKYLINE_GOMP' in s or 'teams.cpp' in s for s in lines),'Timing observer')
            if tool=='make':
                for improved in (True,False):
                    name='skyalign-improved' if improved else 'skyalign'
                    cmds=[s for s in lines if s.endswith('/'+name+'"')]
                    src='improved/src' if improved else 'src'
                    need(len(cmds)==1 and '-I'+src+' ' in cmds[0] and '-rdc=true' in cmds[0]
                         and '-arch=sm_'+arch in cmds[0] and ('improved/bench.cpp' in cmds[0])==improved,name)
            else:
                commands=json.loads((native/'compile_commands.json').read_text())
                for improved in (True,False):
                    name='skyalign-improved' if improved else 'skyalign'
                    src='/SkyCube/'+('improved/' if improved else '')
                    include=(native/'references/SkyCube/CMakeFiles'/(name+'.dir')/'includes_CUDA.rsp').read_text()
                    need(src+'src' in include and ('SkyCube/improved/src' in include)==improved,name+' includes')
                    units=[r for r in commands if 'CMakeFiles/'+name+'.dir/' in r['command']]
                    need(len(units)==3 and all(src in r['file'] for r in units),name+' linked units')
                    need(all('sm_'+arch in r['command'] for r in units if 'nvcc' in r['command']),name+' architecture')
            shaders=[s for s in log.splitlines() if '--ptx ' in s and str(native) in s]
            need(len(shaders)==4 and all('compute_'+compute in s and '--ftz=false' in s and
                 'std=c++17' in s for s in shaders),'PTX settings')
            for name in ('strict','fusion','fusion_iqr','aggregate'):
                file=next(native.rglob(name+'.ptx'))
                need('.target sm_'+compute in file.read_text(), 'PTX target mismatch')
                stages.append(dict(build=tool,profile=profile,shader=name,sha256=digest(file)))
            tools=sorted(programs()-{'skyline-oracle','synthdata'})
            symbols=sp.check_output(['nm',*[native/'bin'/name for name in tools]],text=True)
            need(('__wrap_GOMP_parallel' in symbols)==(profile=='diagnostic'), profile+' observer linkage')
            print(tool,profile,len(lines),'commands, 38 operators, 2 tools, 4 PTX files')
    write(root/'shaders.csv',stages)


if __name__=='__main__':
    if len(sys.argv)!=5:
        sys.exit('builds.py PROFILE_ROOT MAKE_LOG CMAKE_LOG ASSERTION_MAKE_LOG')
    inspect(*map(Path,sys.argv[1:]))
