ARG BASE_IMAGE=robodojo-vr-base:87ff787b25cc
FROM ${BASE_IMAGE}
COPY bundle/RoboDojo /workspace/RoboDojo
COPY robodojo_capture /opt/capture
COPY vr /opt/robodojo-vr
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/robodojo-vr
WORKDIR /workspace/RoboDojo
LABEL org.robodojo.component="isolated-vr-development" org.robodojo.version="0.1.0"
