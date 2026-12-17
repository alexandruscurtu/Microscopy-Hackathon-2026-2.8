FROM python:3.11-slim

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-vlm.txt ./
RUN pip install --no-cache-dir -r requirements-vlm.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY run.sh train_vlm.sh final_7b_submission.sh run_combined_server.sh ./
RUN sed -i 's/\r$//' run.sh train_vlm.sh final_7b_submission.sh run_combined_server.sh \
    && chmod +x run.sh train_vlm.sh final_7b_submission.sh run_combined_server.sh

ENV MPLCONFIGDIR=/tmp/matplotlib

CMD ["./run_combined_server.sh", "final"]
