
#!/usr/bin/env bash
set -o errexit

apt-get update
apt-get install -y portaudio19-dev

pip install -r requirements.txt
