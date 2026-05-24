<#
.SYNOPSIS
    Deploy Cash AI stack to EC2 instance
.DESCRIPTION
    Uploads all project files to the EC2 instance and runs the setup.
    Requires the .pem key file in the project directory.
#>

$ErrorActionPreference = "Stop"

# Configuration
$EC2_IP = "44.200.205.9"
$PEM_FILE = "My-POC2.pem"
$EC2_USER = "ubuntu"
$REMOTE_DIR = "/opt/cash-ai"
$PROJECT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  Cash AI - Deploy to EC2" -ForegroundColor Cyan
Write-Host "  Target: $EC2_USER@$EC2_IP" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan

# Verify .pem file exists
$pemPath = Join-Path $PROJECT_DIR $PEM_FILE
if (-not (Test-Path $pemPath)) {
    Write-Error "PEM file not found: $pemPath"
    exit 1
}

# SSH/SCP common args
$sshArgs = @("-i", $pemPath, "-o", "StrictHostKeyChecking=no")

Write-Host "`n[1/5] Creating remote directories..." -ForegroundColor Yellow
ssh @sshArgs "$EC2_USER@$EC2_IP" "sudo mkdir -p $REMOTE_DIR/{app,docs,guardrails_config/rails,data/qdrant} && sudo chown -R `$USER:`$USER $REMOTE_DIR"

Write-Host "`n[2/5] Uploading project files..." -ForegroundColor Yellow
# Upload docker-compose
scp @sshArgs "$PROJECT_DIR\docker-compose.yml" "${EC2_USER}@${EC2_IP}:${REMOTE_DIR}/docker-compose.yml"

# Upload setup script
scp @sshArgs "$PROJECT_DIR\setup_ec2.sh" "${EC2_USER}@${EC2_IP}:${REMOTE_DIR}/setup_ec2.sh"

# Upload app directory (includes static/ UI)
scp -r @sshArgs "$PROJECT_DIR\app\" "${EC2_USER}@${EC2_IP}:${REMOTE_DIR}/"

# Upload guardrails config
scp -r @sshArgs "$PROJECT_DIR\guardrails_config\*" "${EC2_USER}@${EC2_IP}:${REMOTE_DIR}/guardrails_config/"

# Upload documents
scp @sshArgs "$PROJECT_DIR\doc\*" "${EC2_USER}@${EC2_IP}:${REMOTE_DIR}/docs/"

Write-Host "`n[3/5] Running EC2 setup (Docker, NVIDIA drivers)..." -ForegroundColor Yellow
ssh @sshArgs "$EC2_USER@$EC2_IP" "chmod +x $REMOTE_DIR/setup_ec2.sh && cd $REMOTE_DIR && sudo bash setup_ec2.sh 2>&1"

Write-Host "`n[4/5] Starting services with Docker Compose..." -ForegroundColor Yellow
ssh @sshArgs "$EC2_USER@$EC2_IP" @"
cd $REMOTE_DIR

# Ensure docker group is active
sudo docker compose pull
sudo docker compose build --no-cache cashai-app
sudo docker compose up -d

echo ''
echo 'Waiting for services to start...'
sleep 10
sudo docker compose ps
"@

Write-Host "`n[5/5] Verifying deployment..." -ForegroundColor Yellow
ssh @sshArgs "$EC2_USER@$EC2_IP" @"
echo '--- Container Status ---'
sudo docker compose -f $REMOTE_DIR/docker-compose.yml ps

echo ''
echo '--- GPU Status ---'
nvidia-smi 2>/dev/null || echo 'GPU check requires reboot if drivers were just installed'

echo ''
echo '--- Qdrant Health ---'
curl -s http://localhost:6333/healthz || echo 'Qdrant not ready yet'

echo ''
echo '--- vLLM Health (may take 3-5 min for model loading) ---'
curl -s http://localhost:8000/health || echo 'vLLM still loading model...'
"@

Write-Host "`n=============================================" -ForegroundColor Green
Write-Host "  Deployment Complete!" -ForegroundColor Green
Write-Host "  Chat UI:      http://${EC2_IP}:8080" -ForegroundColor Green
Write-Host "  API Docs:     http://${EC2_IP}:8080/docs" -ForegroundColor Green
Write-Host "  Qdrant UI:    http://${EC2_IP}:6333/dashboard" -ForegroundColor Green
Write-Host "  vLLM API:     http://${EC2_IP}:8000/docs" -ForegroundColor Green
Write-Host "=============================================" -ForegroundColor Green
Write-Host ""
Write-Host "NOTE: vLLM may take 3-5 minutes to load the model." -ForegroundColor Yellow
Write-Host "Monitor with: ssh -i $PEM_FILE $EC2_USER@$EC2_IP 'sudo docker compose -f $REMOTE_DIR/docker-compose.yml logs -f vllm'" -ForegroundColor Yellow
