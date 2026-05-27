#!/bin/bash
LOG_DIR="${1:-/var/log/gpu_monitor}"
INTERVAL="${2:-60}"
LOG_FILE="$LOG_DIR/gpu_$(date +%Y%m%d).log"
mkdir -p "$LOG_DIR"

write_header() {
    if [ ! -f "$LOG_FILE" ]; then
        echo "时间戳,GPU_ID,GPU名称,利用率(%),显存使用(MiB),显存总量(MiB),温度(°C),功耗(W)" >> "$LOG_FILE"
    fi
}

write_header
echo "[INFO] GPU 监控启动，间隔: ${INTERVAL}s，日志: ${LOG_FILE}"

while true; do
    timestamp=$(date +"%Y-%m-%d %H:%M:%S")
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
        --format=csv,noheader,nounits | while IFS="," read -r idx name util mem_used mem_total temp power; do
        echo "${timestamp},${idx// /},${name// /},${util// /},${mem_used// /},${mem_total// /},${temp// /},${power// /}" >> "$LOG_FILE"
    done
    sleep $INTERVAL
done
