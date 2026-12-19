FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
RUN test "$(python -c 'import torch; print(torch.__version__)')" = '2.7.1+cu128'
COPY constraints.txt /tmp/vla-constraints.txt
RUN python -m pip --isolated install --no-cache-dir --constraint /tmp/vla-constraints.txt 'lerobot[peft]==0.4.4' 'transformers==4.57.6' 'peft==0.18.1' 'comet-ml==3.59.1' 'sentencepiece==0.2.1' && python -m pip check && python -m pip freeze --all >/opt/pi05-train.lock
ENV HOME=/tmp HF_HOME=/workspace/storage/.cache/huggingface COMET_MODE=DISABLED PYTHONUNBUFFERED=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
