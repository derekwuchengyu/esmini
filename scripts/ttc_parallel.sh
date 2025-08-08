# Use case:   ./scripts/ttc_parallel.sh 

esmini_path="/home/hcis-s19/Documents/ChengYu/esmini"
param_dist=$esmini_path"/scripts/para_test.xosc"
test_xosc_folder=$esmini_path"/resources/xosc/0806" #single scenario
# test_xosc_folder=$esmini_path"/resources/xosc/built_from_conf/0105" #combined scenario


# scenarios="01SR-ZZ_9.xosc"
# scenarios="01BL-KEEP_1.xosc"
# scenarios="01SR-CI_1.xosc"
# scenarios="01BL-KEEP_02FS-ZZ_1.xosc"
# scenarios="01SR-TL_02FR-TL_996.xosc"
scenarios="*.xosc"
# scenarios="01FL-KEEP_9.xosc"
scenarios="01BR-TR_2.xosc"



log_folder="/media/hcis-s19/DATA/derek/itri/log_speed30"
dat_folder="/media/hcis-s19/DATA/derek/itri/dat_speed30"
# log_folder=$esmini_path"/scripts/logs_comb"
# dat_folder=$esmini_path"/scripts/dat_comb"
metrics_folder="/media/hcis-s19/DATA/derek/itri/ttc_result_speed30"
config_folder="/home/hcis-s19/Documents/ChengYu/hcis_scenario_generation/scenario_config"
config_folder="/home/hcis-s19/Documents/ChengYu/hcis_scenario_generation/scenario_config_combined"

filter='^[^_]+_[^_]+\.xosc$'
filter='^[^_]+_[^_]+_[^_]+\.xosc$'
# filter='01FL-KEEP_02FL-TL_24.xosc'
total_files=$(ls $test_xosc_folder | grep -E $filter | wc -l)
current_file=1

# 跑esmini, 紀錄log, 計算TTC, 更新csv
# for file in $(ls $test_xosc_folder | grep -E '^[^_]+_[^_]+_[^_]+\.xosc$'); do
for file in $(ls $test_xosc_folder | grep -E $filter); do
    file="$test_xosc_folder/$file"
    scenario_name=$(basename "$file" .xosc)
    echo "Processing file: $file ($current_file/$total_files)"
    echo "Processing scenario_name: $scenario_name"
    
    # 如果 metrics.csv 已存在就跳過
    if [ -f "${metrics_folder}/${scenario_name}_metrics.csv" ]; then
        echo "Skipping $scenario_name - metrics file already exists"
        current_file=$((current_file + 1))
        continue
    fi
    
    # 產生測試parameter samples, 並run esmini
    python scripts/paragen.py --osc "$file" --display_param 0 --config_folder "$config_folder" --dat_folder "$dat_folder" 

    
    python scripts/run_distribution.py \
        --osc "$file" \
        --param_dist "$param_dist" \
        --logfile_path "${log_folder}/${scenario_name}.txt" \
        --record "${dat_folder}/${scenario_name}.dat" \
        --csv_logger "${dat_folder}/${scenario_name}.csv" \
        --fixed_timestep 0.1 \
        --headless \
        --log_meta_data \
    && \
    python scripts/log2csv_batch.py \
        --scenario "${scenario_name}" \
        --log_folder "${log_folder}"


    # 紀錄計算每個時刻的TTC、存成CSV, 回頭更新scenario CSV
    python scripts/ttc_parallel.py \
        --scenario  "${scenario_name}" \
        --dat_folder "${dat_folder}" \
        --log_folder "${log_folder}" \
        --metrics_folder "${metrics_folder}" \
        --config_folder "${config_folder}"
    # exit
        
    current_file=$((current_file + 1))
done | tqdm --total $total_files  # >> /dev/null  

        # --disable_controllers \

    # ./bin/replayer --window 2060 2060 1600 800 --res_path "$test_xosc_folder" --file "${scenario_name}_" --dir "$dat_folder" \
    # --capture_screen

    # ffmpeg -f image2 -framerate 30 -i screen_shot_%5d.tga -c:v libx264 -vf format=yuv420p -crf 20 ttc.mp4 -y && ffmpeg -i ttc.mp4 -vf "fps=10,scale=320:-1:flags=lanczos" -c:v pam -f image2pipe - | convert -delay 10 - -loop 0 -layers optimize "${scenario_name}".gif
    # rm -rf screen_shot_*.tga


# python scripts/run_distribution.py --osc 01FL-KEEP_02FL-TL_24.xosc --param_dist scripts/para_test.xosc --logfile_path 01FL-KEEP_02FL-TL_24.txt --csv_logger 01FL-KEEP_02FL-TL_24.csv --fixed_timestep 0.1 --headless --disable_controllers 

# python scripts/paragen.py --osc 01FL-KEEP_02FL-TL_24.xosc --display_param 0

# python scripts/log2csv_batch.py --scenario 01FL-KEEP_02FL-TL_24.xosc --log_folder ./

# python scripts/run_distribution.py --osc resources/xosc/0806/01FL-TL_02FR-TL_1121.xosc --param_dist scripts/para_test.xosc --logfile_path 01FL-TL_02FR-TL_1121.txt --csv_logger ./01FL-TL_02FR-TL_1121.csv --fixed_timestep 0.1 --headless --log_meta_data --record --disable_controllers