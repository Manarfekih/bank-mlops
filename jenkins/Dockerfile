
FROM jenkins/jenkins:lts

USER root

# Install system tools
RUN apt-get update && apt-get install -y \
    curl \
    git \
    docker.io \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# Install Python 3.12
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python

RUN uv python install 3.12 \
    && chmod -R a+rX /opt/uv

USER jenkins
