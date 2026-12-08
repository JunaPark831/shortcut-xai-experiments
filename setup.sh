#!/bin/bash
# 한 번만: 의존성 설치 + CIFAR-10(binary) 받기.   bash setup.sh
# torch / torchvision은 CUDA에 맞는 것이 이미 깔려 있다고 본다.
cd "$(dirname "$0")" || exit 1
pip install -q numpy scipy timm open_clip_torch 2>&1 | tail -1
mkdir -p data/raw && cd data/raw || exit 1
if [ ! -f cifar-10-batches-bin/test_batch.bin ]; then
  curl -sSL -O https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
  echo "c32a1d4ab5d03f1284b67883e8d87530  cifar-10-binary.tar.gz" | md5sum -c - || { echo "체크섬 불일치"; exit 1; }
  tar -xzf cifar-10-binary.tar.gz && rm cifar-10-binary.tar.gz
fi
echo "준비 끝: $(ls cifar-10-batches-bin | wc -l)개 파일"
