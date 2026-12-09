"""SSH ProxyCommand for this workspace's VMware guest."""
import argparse
import ctypes
import pathlib
import re
import socket
import struct
import sys
import threading

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--vmx", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "local/ubuntu/build.vmx")
vmx = parser.parse_args().vmx
cid = int(re.search(r'^vmci0\.id\s*=\s*"(-?\d+)"', vmx.read_text(encoding="utf-8-sig"), re.M)[1]) & 0xffffffff
# Windows VMware vSockets STREAM provider family returned by netsh winsock show catalog.
family = 28
vm = socket.socket(family, socket.SOCK_STREAM, 0)
winsock = ctypes.WinDLL("Ws2_32")
connect = winsock.connect
connect.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]
connect.restype = ctypes.c_int
address = struct.pack("=HHII4x", family, 0, 2222, cid)
if connect(vm.fileno(), address, len(address)) < 0:
    raise OSError(winsock.WSAGetLastError(), "VMware guest SSH socket connection failed")


def send():
    try:
        while data := sys.stdin.buffer.read1(32768):
            vm.sendall(data)
        vm.shutdown(socket.SHUT_WR)
    except OSError:
        pass


threading.Thread(target=send, daemon=True).start()
while data := vm.recv(32768):
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
