#
# Stage 1: Build TA-Lib
# We use a full OS image just to build TA-Lib, which has complex dependencies
#
FROM ubuntu:22.04 as builder

# Install build tools
RUN apt-get update && \
    apt-get install -y \
    build-essential \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Download and build TA-Lib from source
WORKDIR /tmp
RUN wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz && \
    tar -xzf ta-lib-0.4.0-src.tar.gz && \
    cd ta-lib && \
    ./configure --prefix=/usr && \
    make && \
    make install

#
# Stage 2: Build the final Python application
# Now we switch to a slim Python image, which is much smaller
#
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Copy the compiled TA-Lib libraries from the 'builder' stage
COPY --from=builder /usr/lib/libta_lib.so.0* /usr/lib/
COPY --from=builder /usr/include/ta-lib/ta_libc.h /usr/include/ta-lib/

# Set the TA-Lib library path
ENV LD_LIBRARY_PATH=/usr/lib

# Install libgomp.so.1 (needed by lightgbm)
RUN apt-get update && \
    apt-get install -y libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements file and install Python packages
# This includes the 'TA-Lib' Python wrapper, which will now find the libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all your application code
# This includes app.py, utils.py, .env, and your .joblib model
COPY . .

# Expose the port the app runs on (Gunicorn will use 8050)
EXPOSE 8050

# The command to run your app in production using Gunicorn
# It looks for the 'server' variable inside the 'app.py' file.
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:8050", "app:server"]