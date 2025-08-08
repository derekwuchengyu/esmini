# Launch parallel esmini runs as defined by a parameter value distribution
#
# Example:
# python ./scripts/run_distribution.py --osc .\resources\xosc\cut-in.xosc --param_dist .\resources\xosc\cut-in_parameter_set.xosc --fixed_timestep 0.05 --headless
# python ./scripts/run_distribution.py --osc ./resources/xosc/built_from_conf/0105/01BL-KEEP_02FS-ZZ_1.xosc     --param_dist /home/hcis-s19/Documents/ChengYu/esmini-demo/scripts/para_test.xosc     --logfile_path logs_comb/01BL-KEEP_02FS-ZZ_1.txt     --record dat_comb/01BL-KEEP_02FS-ZZ_1.dat     --fixed_timestep 0.05     --headless

from multiprocessing.pool import ThreadPool
import subprocess
import sys
import os.path
import time

if len(sys.argv) < 3:
    print('Usage: {} <esmini args>'.format(os.path.basename(sys.argv[0])))
    print('\nMake sure to add at least:')
    print('  --osc <scenario file>')
    print('  --param_dist <parameter distribution file>')
    print('  --fixed_timestep <timestep>')
    print('  --headless')
    print('\nExample:\n  python {} --osc cut-in.xosc --param_dist param_set.xosc --fixed_timestep 0.05 --headless'.
        format(os.path.basename(sys.argv[0])))
    exit(-1)

# globals
launched = 0
done = 0
n_runs = 0

def print_status():
    print('Launched: {}/{} Done: {}'.format(launched, n_runs, done), end='\r', flush=True)

def launch_scenario(index):
    global launched
    global done
    launched += 1
    print_status()
    p = subprocess.run(
        ['./bin/esmini', '--disable_stdout'] + list(sys.argv[1:]) + ['--param_permutation'] + [str(index)],
        stdout=subprocess.DEVNULL
    )
    done += 1
    print_status()


if __name__ == '__main__':

    osc = os.path.basename(sys.argv[2].split('.')[0])
    record_folder = (os.path.dirname( sys.argv[8]))
    # prio name prefix is in dat folder , then pass
    # print(sys.argv[8]);exit()
    # if 0:
    if any(filename.startswith(f'{osc}_') and filename.endswith('.dat') for filename in os.listdir(record_folder)):
        print('Scenario dat already exists.')
        exit(0)
    else:
        if '--param_dist' in sys.argv:
            param_path = None
            param_dist = sys.argv.index('--param_dist')
            # 檢查後面有沒有值
            if param_dist + 1 < len(sys.argv):
                param_path = sys.argv[param_dist + 1]


                get_perm_cmd = [
                    './bin/esmini',
                    '--osc', param_path,
                    '--param_dist', param_path,
                    '--return_nr_permutations'
                ]
                perm_proc = subprocess.run(get_perm_cmd, stdout=subprocess.PIPE, text=True)
                # print(perm_proc.stdout)
                # 假設輸出格式為 "Nr permutations: N"
                import re
                match = re.search(r'Nr permutations:\s*(\d+)', perm_proc.stdout)
                if match:
                    n_runs = int(match.group(1))
                else:
                    print("無法取得 permutations 數量，請檢查 esmini 輸出。")
                    exit(1)
        else:
            exit(0)
            p = subprocess.run(
                ['./bin/esmini', '--disable_stdout'] + list(sys.argv[1:]) + ['--return_nr_permutations'],
                stdout=subprocess.PIPE,
                text=False
            )
            n_runs = p.returncode

        start_time = time.time()
        
        with ThreadPool() as p:
            p.map(launch_scenario, range(n_runs))
            
        end_time = time.time()
        elapsed_time = end_time - start_time
        # print(f"執行時間: {elapsed_time:.2f} 秒")