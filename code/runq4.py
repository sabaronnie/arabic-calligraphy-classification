import os, sys
os.chdir('/content')
exec(open('/content/work/code/lib_slim.py').read(), globals())
exec(open('/content/work/code/cutcrop.py').read(), globals())
if sys.argv[1] == 'build': build_strips()
else:
    names = sys.argv[1].split(','); seeds = [int(x) for x in sys.argv[2].split(',')]
    run_queue([(CFGS[n], sd) for sd in seeds for n in names])
