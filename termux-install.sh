#!/data/data/com.termux/files/usr/bin/bash
set -eu
PREFIX_VALUE="$PREFIX"
case "$PREFIX_VALUE" in
  /data/data/com.termux/files/usr|/data/user/0/com.termux/files/usr) ;;
  *)
    if [ -z "$TERMUX_VERSION" ]; then
      printf '%s\n' "Este instalador deve ser executado no Termux do Android."
      exit 1
    fi
    ;;
esac
if ! command -v python >/dev/null 2>&1; then
  if ! command -v pkg >/dev/null 2>&1; then
    printf '%s\n' "Comando pkg do Termux não encontrado."
    exit 1
  fi
  printf '%s\n' "Instalando apenas Python pelo repositório do Termux..."
  pkg install -y python
fi
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT/training"
printf '%s\n' "Apollo // Orbit — Termux/Android"
printf '%s\n' "A CLI usa a biblioteca padrão do Python. PyTorch não será instalado."
printf '%s\n' "Inferência Apollo, agentes LLM e ferramentas de sistema ainda estão indisponíveis."
exec python -m apollo.cli "$@"
