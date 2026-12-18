FROM docker.io/rockylinux:10 AS base

ARG USERNAME=dev
ARG DEPOT_PATH=/opt/julia-depot

RUN dnf -y install \
    curl    \
    procps  \
    git     \
    gzip    \
    tar     \
    which

ENV JULIA_DEPOT_PATH ${DEPOT_PATH}
ENV PATH /home/${USERNAME}/.juliaup/bin:/home/${USERNAME}/.julia/bin:${PATH}

RUN useradd -m -s /bin/bash ${USERNAME}
RUN mkdir -p ${DEPOT_PATH} \
&&  mkdir -p /workspace \
&&  chown -R ${USERNAME}:${USERNAME} ${DEPOT_PATH} \
&&  chown -R ${USERNAME}:${USERNAME} /workspace

USER ${USERNAME}
WORKDIR /home/${USERNAME}

FROM base AS juliaup
RUN curl -fsSL https://install.julialang.org | sh -s -- -y

FROM juliaup AS julia
ARG JULIA_VER=1.13.4
RUN juliaup add ${JULIA_VER} \
&&  juliaup default ${JULIA_VER}