# Ubuntu 18.04 ships OpenCV 3.2, which still has the C API (cv.h, IplImage) that motld's Trajectory.h and the
# 2015 code use. OpenCV 4 removed it.
FROM ubuntu:18.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        g++ make pkg-config libopencv-dev parallel \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# motld headers are mounted/copied into /src/motld (not distributed with this repository)
COPY handtld_batch.cpp /src/
COPY motld/ /src/motld/
RUN g++ -Wall -O3 -fopenmp -std=c++11 handtld_batch.cpp -o /usr/local/bin/handtld_batch \
        $(pkg-config opencv --cflags --libs) -I/usr/include/opencv
ENTRYPOINT ["handtld_batch"]
