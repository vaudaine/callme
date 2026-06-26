#!/bin/bash
# ============================================================
#  install.sh — installation Callme sur Linux/WSL
#  Lance avec : bash install.sh
#  Ou :        chmod +x install.sh && ./install.sh
#
#  Ordre d'installation :
#       1. Dépendances système (apt)
#       2. CUDA Toolkit 12.8 (sans drivers - viennent de Windows)
#       3. venv Python 3.11
#       4. numpy < 2.0
#       5. PyTorch 2.9.0 + CUDA 12.8
#       6. cuDNN 9 (via pip nvidia-cudnn-cu12, pas apt)
#       7. F5-TTS depuis git (mode editable + train)
#       8. requirements.txt
#       9. llama-cpp-python (compilé avec CUDA)
# ============================================================

set -e

# ── Couleurs ─────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
GRAY='\033[0;90m'
NC='\033[0m'

step() { echo -e "\n${CYAN}=== $1 ===${NC}"; }
ok()   { echo -e "${GREEN}OK  $1${NC}"; }
warn() { echo -e "${YELLOW}!   $1${NC}"; }
err()  { echo -e "${RED}ERR $1${NC}"; exit 1; }
info() { echo -e "${GRAY}    $1${NC}"; }

# ── Détection WSL ────────────────────────────────────────────
IS_WSL=false
if grep -qi microsoft /proc/version 2>/dev/null; then
    IS_WSL=true
    info "Environnement WSL2 détecté"
fi

# ── 1. Dépendances système ───────────────────────────────────
step "1/9 Vérification des dépendances système"

NEED_INSTALL=()
command -v python3.11 >/dev/null 2>&1 || NEED_INSTALL+=("python3.11" "python3.11-venv" "python3.11-dev")
command -v git        >/dev/null 2>&1 || NEED_INSTALL+=("git")
command -v ffmpeg     >/dev/null 2>&1 || NEED_INSTALL+=("ffmpeg")
command -v cmake      >/dev/null 2>&1 || NEED_INSTALL+=("cmake" "build-essential")
command -v wget       >/dev/null 2>&1 || NEED_INSTALL+=("wget")

# Headers FFmpeg pour PyAV (dépendance F5-TTS)
dpkg -s libavformat-dev >/dev/null 2>&1 || NEED_INSTALL+=(
    "libavformat-dev" "libavcodec-dev" "libavdevice-dev"
    "libavutil-dev" "libswscale-dev" "libswresample-dev" "libavfilter-dev"
)

# Audio
dpkg -s libsndfile1 >/dev/null 2>&1 || NEED_INSTALL+=("libsndfile1" "libportaudio2")

if [ ${#NEED_INSTALL[@]} -gt 0 ]; then
    warn "Paquets manquants : ${NEED_INSTALL[*]}"

    # PPA deadsnakes pour Python 3.11 si nécessaire
    if ! apt-cache show python3.11 >/dev/null 2>&1; then
        info "Ajout du PPA deadsnakes pour Python 3.11..."
        sudo apt update
        sudo apt install -y software-properties-common
        sudo add-apt-repository -y ppa:deadsnakes/ppa
    fi

    sudo apt update
    sudo apt install -y "${NEED_INSTALL[@]}"
    ok "Dépendances système installées"
else
    ok "Toutes les dépendances système sont présentes"
fi

# ── 2. CUDA Toolkit 12.8 ─────────────────────────────────────
step "2/9 Installation du CUDA Toolkit 12.8"

if command -v nvcc >/dev/null 2>&1; then
    NVCC_VERSION=$(nvcc --version | grep -oP 'release \K[0-9.]+')
    ok "CUDA Toolkit déjà installé : version $NVCC_VERSION"
else
    info "Installation depuis le dépôt officiel NVIDIA..."
    info "Sur WSL2 : toolkit seulement, les drivers viennent de Windows"

    # Ajoute le keyring CUDA pour WSL
    cd /tmp
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    rm cuda-keyring_1.1-1_all.deb
    cd - >/dev/null

    sudo apt update
    sudo apt install -y cuda-toolkit-12-8

    # Ajoute CUDA au PATH
    if ! grep -q "cuda-12.8" ~/.bashrc; then
        echo "" >> ~/.bashrc
        echo "# CUDA 12.8" >> ~/.bashrc
        echo "export PATH=/usr/local/cuda-12.8/bin:\$PATH" >> ~/.bashrc
        echo "export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:\$LD_LIBRARY_PATH" >> ~/.bashrc
    fi
    export PATH=/usr/local/cuda-12.8/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH

    ok "CUDA Toolkit 12.8 installé"
fi

if ! command -v nvcc >/dev/null 2>&1; then
    err "nvcc toujours indisponible. Lance : source ~/.bashrc puis relance le script."
fi

# ── 3. Vérification du driver NVIDIA ─────────────────────────
step "3/9 Vérification du GPU NVIDIA"
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    DRIVER_CUDA=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9.]+' | head -1)
    ok "GPU détecté : $GPU_NAME"
    ok "Driver CUDA : $DRIVER_CUDA"
else
    err "nvidia-smi indisponible. Vérifie que les drivers NVIDIA Windows sont à jour."
fi

# ── 4. Création du venv ──────────────────────────────────────
step "4/9 Création du venv Python 3.11"
if [ -d "venv" ]; then
    warn "Le dossier venv existe déjà, on le recrée..."
    rm -rf venv
fi
python3.11 -m venv venv
source venv/bin/activate
ok "venv créé et activé"
pip install --upgrade pip wheel setuptools
ok "pip à jour"

# ── 5. NumPy < 2.0 ───────────────────────────────────────────
step "5/9 Installation de NumPy (< 2.0 requis par F5-TTS)"
pip install "numpy>=1.26.4,<2.0"
ok "NumPy installé"

# ── 6. PyTorch 2.11.0 + CUDA 12.6 ─────────────────────────────
step "6/9 Installation de PyTorch 2.11.0 avec CUDA 12.6"
info "Adapte cu126 si ta version CUDA est différente (cu121, cu124...)"
pip install torch==2.11.0+cu126 torchaudio==2.11.0+cu126 \
    --extra-index-url https://download.pytorch.org/whl/cu126
ok "PyTorch 2.11.0+cu126 installé"

# ── 7. cuDNN 9 via pip ───────────────────────────────────────
step "7/9 Installation de cuDNN 9 (via pip)"
info "Le paquet apt cudnn9-cuda-12 n'existe pas dans le depot WSL."
info "NVIDIA fournit cuDNN directement via pip — plus simple et fiable."
pip install nvidia-cudnn-cu12
ok "cuDNN 9 installé (nvidia-cudnn-cu12)"

# ── 8. F5-TTS depuis GitHub (mode editable + train) ──────────
step "8/9 Installation de F5-TTS depuis GitHub (mode train)"
info "Mode editable : code modifiable dans ./F5-TTS/"
info "Option [train] : dépendances pour le fine-tuning de ta voix"

if [ -d "F5-TTS" ]; then
    warn "Dossier F5-TTS existe déjà - mise à jour..."
    cd F5-TTS && git pull && cd ..
else
    info "Clonage depuis https://github.com/SWivid/F5-TTS ..."
    git clone https://github.com/SWivid/F5-TTS.git
    ok "Dépôt cloné dans ./F5-TTS/"
fi

cd F5-TTS
pip install -e ".[train]"
cd ..
ok "F5-TTS installé en mode editable avec support fine-tuning"

# ── 9. Reste des dépendances + llama-cpp-python ──────────────
step "9/9 Installation des dépendances Callme + llama-cpp-python"

if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    ok "Dépendances Callme installées"
else
    warn "requirements.txt non trouvé, on continue..."
fi

info "Compilation de llama-cpp-python avec CUDA (5-10 min)..."
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 \
    pip install llama-cpp-python --no-cache-dir
ok "llama-cpp-python installé avec CUDA"

# ── Vérifications finales ────────────────────────────────────
step "Vérifications finales"

nvcc_v=$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9.]+' || echo "non trouvé")
ok "nvcc : $nvcc_v"

python - <<'EOF'
import torch, sys
cuda_ok = torch.cuda.is_available()
print(f"\033[0;32mOK  PyTorch CUDA : {torch.cuda.get_device_name(0)}\033[0m" if cuda_ok else "\033[1;33m!   PyTorch ne voit pas le GPU\033[0m")
cudnn_ok = torch.backends.cudnn.is_available()
print(f"\033[0;32mOK  cuDNN : {torch.backends.cudnn.version()}\033[0m" if cudnn_ok else "\033[1;33m!   cuDNN non disponible\033[0m")
EOF

python -c "import f5_tts; print('\033[0;32mOK  F5-TTS importable\033[0m')" 2>/dev/null \
    || echo -e "\033[1;33m!   F5-TTS non importable\033[0m"

python -c "import llama_cpp; print('\033[0;32mOK  llama-cpp-python importable\033[0m')" 2>/dev/null \
    || echo -e "\033[1;33m!   llama-cpp-python non importable\033[0m"

# ── Dossiers ─────────────────────────────────────────────────
for folder in models voices logs; do
    [ ! -d "$folder" ] && mkdir -p "$folder" && ok "Dossier '$folder' créé"
done

# ── Résumé ───────────────────────────────────────────────────
echo ""
echo -e "${GREEN}=============================================${NC}"
echo -e "${GREEN}  Installation terminée !${NC}"
echo -e "${GREEN}=============================================${NC}"
echo ""
echo -e "${YELLOW}IMPORTANT : recharge ton shell pour CUDA dans le PATH :${NC}"
echo "  source ~/.bashrc"
echo ""
echo -e "${CYAN}Activer le venv (à chaque session) :${NC}"
echo "  source venv/bin/activate"
echo ""
echo -e "${CYAN}Fine-tuner F5-TTS sur ta voix :${NC}"
echo "  source venv/bin/activate"
echo "  f5-tts_finetune-cli --help"
echo ""
echo -e "${CYAN}Lancer le serveur Callme :${NC}"
echo "  source venv/bin/activate"
echo "  python server.py"
echo ""
