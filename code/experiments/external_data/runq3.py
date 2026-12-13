import os, sys
os.chdir('/content')
exec(open('/content/work/code/lib_slim.py').read(), globals())
exec(open('/content/work/code/hicma_exp2.py').read(), globals())
exec(open('/content/work/code/hicma_rp.py').read(), globals())
names = sys.argv[1].split(','); seeds = [int(s) for s in sys.argv[2].split(',')]
run_queue([(CFGS[n], s) for s in seeds for n in names])
