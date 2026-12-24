FROM python:3.10.22-slim-bookworm
WORKDIR /build
COPY pyproject.toml requirements-*.txt ./
COPY papyron papyron
COPY papyron_core papyron_core
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu torchvision==0.29.2+cpu
RUN python -m pip install --no-cache-dir -r requirements-worker.txt . && python -m pip check
WORKDIR /work
ENV PYTHONUNBUFFERED=1
VOLUME ["/work/.papyron"]
ENTRYPOINT ["papyron"]
CMD ["benchmark"]
