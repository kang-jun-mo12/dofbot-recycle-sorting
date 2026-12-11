"""Pi 주소 한 곳에서 관리. 핫스팟이 바뀌면 Pi 주소도 바뀝니다 (2026-11-30: 172.20.10.2 -> 172.20.10.13).

우선순위: 환경변수 DOFBOT_PI > 이 폴더의 pi_host.txt > 172.20.10.2
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_FILE = os.path.join(_HERE, "pi_host.txt")


def _load():
    if os.environ.get("DOFBOT_PI"):
        return os.environ["DOFBOT_PI"].strip()
    if os.path.exists(_FILE):
        s = open(_FILE, encoding="utf-8").read().strip()
        if s:
            return s
    return "172.20.10.2"


PI = _load()
