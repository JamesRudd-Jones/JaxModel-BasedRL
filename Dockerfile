# syntax=docker/dockerfile:1
# python version is passed in by job_script_generator.build_docker() from requires-python in pyproject.toml
# includes a default arg if one builds the docker by hand rather than using the file
ARG PYTHON_VERSION=3.10

FROM python:${PYTHON_VERSION}-bookworm AS base

RUN python -m pip install -U pip setuptools wheel pdm

COPY pyproject.toml pdm.lock /project/
WORKDIR /project

RUN pdm export --no-hashes --prod -o /requirements.txt  # --prod ensures only dependencies are exported and not dev

FROM python:${PYTHON_VERSION}-bookworm AS prod

COPY --from=base /requirements.txt /requirements.txt

RUN python -m pip install --no-cache-dir -r /requirements.txt

ENV PYTHONNOUSERSITE=1
# prevents adding the per-user site-packages directory

RUN groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 -m app

USER app
