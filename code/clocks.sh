#!/bin/bash
c=$(cat /sys/devices/system/cpu/cpu[0-5]/cpufreq/scaling_max_freq | sort -u | tr '\n' ' ')
g=$(cat /sys/devices/platform/17000000.gpu/devfreq_dev/governor /sys/devices/platform/17000000.gpu/devfreq_dev/max_freq | tr '\n' ' ')
e=$(cat /sys/class/devfreq/bwmgr/max_freq)
echo "cpu_max ${c}gpu ${g}emc_max $e"
