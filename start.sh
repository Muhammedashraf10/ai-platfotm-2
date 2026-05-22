#!/bin/bash
# Cash AI - Stack startup script
# Usage: bash start.sh [--logs] [--restart]
set -euo pipefail

COMPOSE_FILE="/opt/cash-ai/docker-compose.yml"
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${CYAN}[$(date +%H:%M:%S)]${NC} $*"; }
ok()   { echo -e "${GREEN}✔${NC} $*"; }
warn() { echo -e "${YELLOW}⚠${NC} $*"; }
fail() { echo -e "${RED}✘${NC} $*"; }

SHOW_LOGS=false
RESTART=false
for arg in "$@"; do
  [[ "$arg" == "--logs"    ]] && SHOW_LOGS=true
  [[ "$arg" == "--restart" ]] && RESTART=true
done

echo ""
echo -e "${CYAN}=============================================${NC}"
echo -e "${CYAN}       Cash AI Platform - Startup           ${NC}"
echo -e "${CYAN}=============================================${NC}"
echo ""

# ── GPU check ──────────────────────────────────────────────
log "Checking GPU..."
if nvidia-smi &>/dev/null; then
  GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
  ok "GPU detected: $GPU"
else
  warn "nvidia-smi not found — vLLM will not start without GPU"
fi

# ── Docker check ────────────────────────────────────────────
log "Checking Docker..."
if ! docker info &>/dev/null; then
  fail "Docker daemon not running. Starting..."
  sudo systemctl start docker
  sleep 3
fi
ok "Docker is running"

# ── Restart / Up ────────────────────────────────────────────
if $RESTART; then
  log "Stopping existing containers..."
  sudo docker compose -f "$COMPOSE_FILE" down --remove-orphans
  echo ""
fi

log "Starting stack (docker compose up -d)..."
sudo docker compose -f "$COMPOSE_FILE" up -d
echo ""

# ── Wait for Qdrant ─────────────────────────────────────────
log "Waiting for Qdrant to become healthy..."
TIMEOUT=60
ELAPSED=0
while true; do
  STATUS=$(sudo docker inspect --format='{{.State.Health.Status}}' cash-ai-qdrant 2>/dev/null || echo "missing")
  if [[ "$STATUS" == "healthy" ]]; then
    ok "Qdrant is healthy"
    break
  fi
  if (( ELAPSED >= TIMEOUT )); then
    fail "Qdrant did not become healthy after ${TIMEOUT}s"
    sudo docker logs --tail 20 cash-ai-qdrant
    exit 1
  fi
  sleep 5
  ELAPSED=$((ELAPSED + 5))
  echo -ne "  ... ${ELAPSED}s (status: ${STATUS})\r"
done

# ── Wait for vLLM ───────────────────────────────────────────
log "Waiting for vLLM to load Gemma 3 27B (this takes 3-5 min)..."
TIMEOUT=600
ELAPSED=0
while true; do
  if curl -sf http://localhost:8000/health &>/dev/null; then
    ok "vLLM is ready"
    break
  fi
  # Check if container exited with error
  STATE=$(sudo docker inspect --format='{{.State.Status}}' cash-ai-vllm 2>/dev/null || echo "missing")
  if [[ "$STATE" == "exited" ]]; then
    fail "vLLM container exited unexpectedly"
    sudo docker logs --tail 30 cash-ai-vllm
    exit 1
  fi
  if (( ELAPSED >= TIMEOUT )); then
    fail "vLLM did not become ready after ${TIMEOUT}s"
    sudo docker logs --tail 30 cash-ai-vllm
    exit 1
  fi
  sleep 10
  ELAPSED=$((ELAPSED + 10))
  # Show GPU memory so user can see model loading progress
  MEM=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "N/A")
  echo -ne "  ... ${ELAPSED}s | GPU mem: ${MEM}\r"
done

# ── Wait for App ────────────────────────────────────────────
log "Waiting for Cash AI app..."
TIMEOUT=60
ELAPSED=0
while true; do
  HEALTH=$(curl -sf http://localhost:8080/health 2>/dev/null || echo "")
  if echo "$HEALTH" | grep -q '"status":"healthy"'; then
    ok "Cash AI app is healthy"
    break
  fi
  if (( ELAPSED >= TIMEOUT )); then
    fail "App did not become healthy after ${TIMEOUT}s"
    sudo docker logs --tail 20 cash-ai-app 2>/dev/null || true
    exit 1
  fi
  sleep 5
  ELAPSED=$((ELAPSED + 5))
  echo -ne "  ... ${ELAPSED}s\r"
done

# ── Final status ────────────────────────────────────────────
echo ""
echo -e "${GREEN}=============================================${NC}"
echo -e "${GREEN}       Stack is LIVE!                        ${NC}"
echo -e "${GREEN}=============================================${NC}"
echo ""
sudo docker compose -f "$COMPOSE_FILE" ps
echo ""

# Get public IP
PUBLIC_IP=$(curl -sf http://169.254.169.254/latest/meta-data/public-hostname 2>/dev/null \
  || curl -sf http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null \
  || echo "your-ec2-ip")

echo -e "  ${CYAN}Chat UI :${NC}  http://${PUBLIC_IP}:8080"
echo -e "  ${CYAN}API Docs:${NC}  http://${PUBLIC_IP}:8080/docs"
echo -e "  ${CYAN}Qdrant  :${NC}  http://${PUBLIC_IP}:6333/dashboard"
echo ""

# Optionally tail logs
if $SHOW_LOGS; then
  echo -e "${YELLOW}Tailing logs (Ctrl+C to stop)...${NC}"
  sudo docker compose -f "$COMPOSE_FILE" logs -f
fi
