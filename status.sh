#!/bin/bash
# Cash AI - Stack status checker
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

COMPOSE_FILE="/opt/cash-ai/docker-compose.yml"

echo ""
echo -e "${CYAN}=============================================${NC}"
echo -e "${CYAN}         Cash AI - Stack Status             ${NC}"
echo -e "${CYAN}=============================================${NC}"
echo ""

# Container status
echo -e "${CYAN}--- Containers ---${NC}"
sudo docker compose -f "$COMPOSE_FILE" ps --format "table {{.Name}}\t{{.Status}}\t{{.Ports}}" 2>/dev/null
echo ""

# GPU status
echo -e "${CYAN}--- GPU ---${NC}"
if nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu \
     --format=csv,noheader 2>/dev/null; then
  :
else
  echo "nvidia-smi not available"
fi
echo ""

# Health endpoints
echo -e "${CYAN}--- Health Endpoints ---${NC}"

APP_HEALTH=$(curl -sf --max-time 3 http://localhost:8080/health 2>/dev/null || echo '{"status":"unreachable"}')
echo -n "  App (8080):   "
echo "$APP_HEALTH" | grep -q '"status":"healthy"' \
  && echo -e "${GREEN}healthy${NC} $APP_HEALTH" \
  || echo -e "${YELLOW}$APP_HEALTH${NC}"

VLLM_HEALTH=$(curl -sf --max-time 3 http://localhost:8000/health 2>/dev/null && echo "ok" || echo "not ready")
echo -n "  vLLM (8000):  "
[ "$VLLM_HEALTH" = "ok" ] \
  && echo -e "${GREEN}healthy${NC}" \
  || echo -e "${YELLOW}$VLLM_HEALTH${NC}"

QDRANT_HEALTH=$(curl -sf --max-time 3 http://localhost:6333/healthz 2>/dev/null || echo "not ready")
echo -n "  Qdrant (6333): "
echo "$QDRANT_HEALTH" | grep -qi "ok\|healthy" \
  && echo -e "${GREEN}healthy${NC}" \
  || echo -e "${YELLOW}$QDRANT_HEALTH${NC}"
echo ""

# Disk
echo -e "${CYAN}--- Disk ---${NC}"
df -h / | tail -1 | awk '{print "  Root: "$3" used / "$2" total ("$5" full)"}'
echo ""

# Public IP
PUBLIC_IP=$(curl -sf --max-time 3 http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo "unknown")
echo -e "${CYAN}--- Access ---${NC}"
echo "  Chat UI:     http://${PUBLIC_IP}:8080"
echo "  Qdrant UI:   http://${PUBLIC_IP}:6333/dashboard"
echo "  vLLM API:    http://${PUBLIC_IP}:8000/docs"
echo ""
