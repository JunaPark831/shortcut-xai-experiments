#!/bin/bash
# vast.ai 인스턴스 안에서 실행한다.   bash remote.sh
# ① 의존성 설치와 CIFAR-10 받기(setup.sh) ② 축소판을 실제 가중치·GPU로 한 번 (내려받기와 CUDA 경로 확인) ③ 본 실행을 뒤에서 시작.
# 본 실행이 끝나면 인스턴스가 스스로 멈춘다 (맥이 꺼져 있어도 GPU 요금이 더 나가지 않게).
cd "$(dirname "$0")" || exit 1
bash setup.sh && pip install -q vastai 2>&1 | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python run.py all --smoke > smoke.log 2>&1
if [ "$?" != "0" ]; then echo "SMOKE 실패 - 본 실행을 시작하지 않음"; tail -30 smoke.log; exit 1; fi
echo "SMOKE 통과: $(grep -c ' ok ' smoke.log)개 작업"
rm -rf runs_smoke
# 인스턴스 자신의 id와 전용 키 (ssh 세션에는 안 보일 수 있어 1번 프로세스의 환경에서 읽는다)
for v in CONTAINER_ID CONTAINER_API_KEY; do
  [ -n "${!v}" ] || export "$v=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$v=//p")"
done
nohup sh -c 'python run.py all > run.log 2>&1; echo "ALL DONE $(date)" >> run.log; sleep 600;
             vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" >> run.log 2>&1' > /dev/null 2>&1 &
echo "본 실행 시작 (pid $!). 자동 정지 준비: CONTAINER_ID=${CONTAINER_ID:-없음}"
