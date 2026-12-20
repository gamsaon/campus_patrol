# Optional environment for reproducing the Humble build and test.
FROM osrf/ros:humble-desktop
COPY packages.txt /tmp/patrol-packages.txt
RUN apt-get -o Acquire::Retries=3 update && DEBIAN_FRONTEND=noninteractive \
    apt-get -o Acquire::Retries=3 install --no-install-recommends -y \
    $(cat /tmp/patrol-packages.txt) git curl ca-certificates python3-pytest \
    libgl1 libegl1 libglx0 libgtk-3-0 libnss3 libpulse0 libasound2 \
    libxrandr2 libxcursor1 libxi6 libxinerama1 libxss1 && rm -rf /var/lib/apt/lists/*
