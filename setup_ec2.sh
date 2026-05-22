#!/bin/bash
set -euo pipefail

echo "============================================="
echo "  Cash AI Platform - EC2 Setup Script"
echo "  Instance: g6d.2xlarge (NVIDIA L4 24GB)"
echo "============================================="

# Update system
echo "[1/8] Updating system packages..."
sudo apt-get update -y && sudo apt-get upgrade -y

# Install essentials
echo "[2/8] Installing essential packages..."
sudo apt-get install -y \
    apt-transport-https \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    software-properties-common \
    python3-pip \
    python3-venv \
    unzip \
    jq

# Install Docker
echo "[3/8] Installing Docker..."
if ! command -v docker &> /dev/null; then
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    sudo usermod -aG docker $USER
    rm get-docker.sh
else
    echo "Docker already installed."
fi

# Install Docker Compose plugin
echo "[4/8] Installing Docker Compose..."
sudo apt-get install -y docker-compose-plugin || {
    DOCKER_COMPOSE_VERSION="v2.27.0"
    sudo curl -L "https://github.com/docker/compose/releases/download/${DOCKER_COMPOSE_VERSION}/docker-compose-$(uname -s)-$(uname -m)" \
        -o /usr/local/bin/docker-compose
    sudo chmod +x /usr/local/bin/docker-compose
}

# Install NVIDIA drivers and CUDA toolkit
echo "[5/8] Installing NVIDIA drivers and CUDA..."
if ! command -v nvidia-smi &> /dev/null; then
    # Add NVIDIA package repository
    distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
        sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L "https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list" | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

    sudo apt-get update -y

    # Install NVIDIA driver (L4 compatible)
    sudo apt-get install -y nvidia-driver-550-server
    
    # Install NVIDIA Container Toolkit
    sudo apt-get install -y nvidia-container-toolkit
    
    # Configure Docker runtime
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
    
    echo "NVIDIA driver installed. A REBOOT may be required."
else
    echo "NVIDIA driver already installed."
    nvidia-smi
fi

# Install NVIDIA Container Toolkit (if driver was already present)
echo "[6/8] Ensuring NVIDIA Container Toolkit..."
if ! dpkg -l | grep -q nvidia-container-toolkit; then
    distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
        sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 2>/dev/null || true
    curl -s -L "https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list" | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
    sudo apt-get update -y
    sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
fi

# Create project directory
echo "[7/8] Setting up project directory..."
sudo mkdir -p /opt/cash-ai/{app,data/qdrant,docs,guardrails_config/rails}
sudo chown -R $USER:$USER /opt/cash-ai

# Verify GPU access from Docker
echo "[8/8] Verifying GPU access in Docker..."
sudo docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi || {
    echo "WARNING: GPU not accessible from Docker. You may need to reboot first."
    echo "Run: sudo reboot"
    echo "Then re-run: cd /opt/cash-ai && docker compose up -d"
}

echo ""
echo "============================================="
echo "  EC2 Setup Complete!"
echo "  Project directory: /opt/cash-ai"
echo "  Next: Upload project files and run docker compose"
echo "============================================="
