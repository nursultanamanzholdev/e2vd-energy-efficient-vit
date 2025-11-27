#!/bin/bash

date=$1

mkdir -p "${date}"

measure_interval=100

models=(
    "efficientvit_b1"
    "levit_192"
    "levit_conv_192"
    "tiny_vit_5m"
    "tiny_vit_5m_distilled"
    "tiny_vit_11m"
    "tiny_vit_11m_distilled"
    "tiny_vit_21m"
    "tiny_vit_21m_distilled"
    "poolformerv2_s24"
    "deit_small"
    "deit_small_distilled"
    "vit_s"
)

for model in "${models[@]}"; do
    model_dir="${date}/${model}"
    mkdir -p "${model_dir}"

    tegrastats --interval $measure_interval --logfile "${model_dir}/${model}_tegrastats_measure.txt" & pid=$!

    trap "kill ${pid}; exit" INT

    start_timestamp=$(date '+%s%3N')

    python3.8 /home/esrg/Desktop/efficient_vit_new/${model}.py "${model_dir}" > "${model_dir}/${model}.txt"

    end_timestamp=$(date '+%s%3N')

    kill $pid

    execution_time=$(($end_timestamp - $start_timestamp))

    echo "Model,Time (in ms)" > "${model_dir}/execution_times.csv"
    echo "${model},${execution_time}" >> "${model_dir}/execution_times.csv"
done

echo "Script execution is finished!"