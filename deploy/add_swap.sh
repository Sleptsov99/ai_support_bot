#!/usr/bin/env bash
# 4 GB swap so that a memory spike does not kill the bot (the server has 8 GB and no swap). Safe to run twice.
set -euo pipefail
SIZE="${1:-4G}"
if swapon --show | grep -q '/swapfile'; then
  echo "swap is already on:"; swapon --show; exit 0
fi
fallocate -l "$SIZE" /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=$(( ${SIZE%G} * 1024 ))
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
# use swap only under pressure
sysctl -w vm.swappiness=10 >/dev/null
grep -q '^vm.swappiness' /etc/sysctl.conf || echo 'vm.swappiness=10' >> /etc/sysctl.conf
swapon --show; free -h
