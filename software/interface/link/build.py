"""Build the local timing loop. PyMatching supplies all non-tabulated matchings."""
from pathlib import Path
import sys,subprocess,numpy as np
D=Path(__file__).resolve().parent
dev=Path('C:/Program Files (x86)')
compiler=sorted((dev/'Microsoft Visual Studio'/'2022').glob('*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe'))[-1]
ms=compiler.parents[3]
sdk=dev/'Windows Kits'/'10'
sdkver=sorted(p.name for p in (sdk/'Include').iterdir() if (p/'um'/'windows.h').exists())[-1]
py=Path(sys.base_prefix)
inc=[ms/'include',py/'include',Path(np.get_include())]+[sdk/'Include'/sdkver/k for k in ('ucrt','um','shared')]
libs=[ms/'lib'/'x64',py/'libs']+[sdk/'Lib'/sdkver/k/'x64' for k in ('ucrt','um')]
assert all(p.is_dir() for p in inc+libs)
cmd=[str(compiler),'/nologo','/LD','/std:c++20','/EHsc','/arch:AVX2','/O2','/MD','/utf-8','/DNOMINMAX','/DWIN32_LEAN_AND_MEAN']
subprocess.run(cmd+['/I'+str(p) for p in inc]+['engine.cpp','/link','/OUT:engine.pyd']+['/LIBPATH:'+str(p) for p in libs]+['kernel32.lib'],cwd=D,check=True)
print('Built for',sys.version.split()[0],compiler,sdkver)
