"""Configure an offline VMware guest and its repository-relative shared folders."""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vmx', type=Path, default=here / 'local/ubuntu/build.vmx')
    parser.add_argument('--local-dir', type=Path, default=here / 'local', help='Local seed/key/cache directory')
    parser.add_argument('--initialize', action='store_true', help='Create cloud-init seed for a NEW guest only')
    parser.add_argument('--memory-mb', type=int, default=9216)
    parser.add_argument('--cpus', type=int, default=6)
    args = parser.parse_args()
    vmx = args.vmx.resolve(strict=True)
    if list(vmx.parent.glob('*.lck')):
        parser.error('Power off the guest before changing its configuration (VMware lock files exist).')
    local = args.local_dir.resolve()
    models = here.parent
    repo = models.parents[1]
    shares = [('source', repo, False), ('assets', models / 'tools/local/build-assets', False),
              ('model', models / 'gemma4/output/hf', False), ('output', local / 'output', True),
              ('gemma-output', models / 'gemma4/output', True),
              ('qwen-output', models / 'qwen3_5/output', True), ('models', models, False)]
    settings = {'.encoding': 'UTF-8', 'displayName': 'CANN model build',
                'memsize': str(args.memory_mb), 'numvcpus': str(args.cpus),
                'isolation.tools.hgfs.disable': 'FALSE', 'sharedFolder.maxNum': str(len(shares)),
                'ide1:0.fileName': str(local / 'seed.iso'), 'serial0.fileName': str(local / 'serial.log')}
    for i, (name, path, writable) in enumerate(shares):
        path.mkdir(parents=True, exist_ok=True)
        for key, value in {'present': 'TRUE', 'enabled': 'TRUE', 'guestName': name,
                           'hostPath': str(path.resolve()), 'readAccess': 'TRUE',
                           'writeAccess': 'TRUE' if writable else 'FALSE', 'expiration': 'never'}.items():
            settings[f'sharedFolder{i}.{key}'] = value
    if args.initialize:
        import pycdlib
        pub = (local / 'ubuntu_ed25519.pub').read_text(encoding='ascii').strip()
        if not pub.startswith('ssh-ed25519 '):
            parser.error('Expected an OpenSSH Ed25519 public key')
        user = '''#cloud-config
hostname: cann-build
manage_etc_hosts: true
disable_root: true
ssh_pwauth: false
users:
  - name: ubuntu
    groups: [adm, sudo]
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    lock_passwd: true
    ssh_authorized_keys:
      - PUBLICKEY
growpart:
  mode: auto
  devices: ['/']
resize_rootfs: true
write_files:
  - path: /etc/systemd/system/cann-ssh.socket
    permissions: '0644'
    content: |
      [Unit]
      Description=SSH via VMware host socket
      [Socket]
      ListenStream=vsock::2222
      [Install]
      WantedBy=sockets.target
  - path: /etc/systemd/system/cann-ssh.service
    permissions: '0644'
    content: |
      [Unit]
      Requires=cann-ssh.socket
      After=ssh.service
      [Service]
      ExecStart=/lib/systemd/systemd-socket-proxyd 127.0.0.1:22
runcmd:
  - [mkdir, -p, /mnt/hgfs]
  - [sh, -c, 'grep -q "^.host:/ " /etc/fstab || echo ".host:/ /mnt/hgfs fuse.vmhgfs-fuse defaults,allow_other,uid=1000,gid=1000,nofail 0 0" >> /etc/fstab']
  - [mount, -a]
  - [systemctl, daemon-reload]
  - [systemctl, enable, --now, cann-ssh.socket]
'''.replace('PUBLICKEY', pub)
        metadata = json.dumps({'instance-id': 'cann-model-build', 'local-hostname': 'cann-build'})
        network = 'version: 2\nethernets:\n  vmnat:\n    match: {name: "e*"}\n    dhcp4: true\n    optional: true\n'
        iso = pycdlib.PyCdlib()
        iso.new(vol_ident='cidata', interchange_level=3, rock_ridge='1.09', joliet=3)
        for name, value in [('meta-data', metadata), ('user-data', user), ('network-config', network)]:
            raw = value.encode('utf-8')
            iso.add_fp(io.BytesIO(raw), len(raw), iso_path='/' + name.upper().replace('-', '_') + '.;1',
                       rr_name=name, joliet_path='/' + name)
        iso.write(str(local / 'seed.iso'))
        iso.close()
        # Ubuntu VMware images can select either NoCloud or OVF/VMware data.
        # Supply the same initialization payload through both supported routes.
        encode = lambda value: base64.b64encode(value.encode('utf-8')).decode('ascii')
        namespace = 'http://schemas.dmtf.org/ovf/environment/1'
        ET.register_namespace('oe', namespace)
        environment = ET.Element('{' + namespace + '}Environment')
        section = ET.SubElement(environment, '{' + namespace + '}PropertySection')
        for key, value in {'instance-id': 'cann-model-build', 'hostname': 'cann-build',
                           'user-data': encode(user), 'public-keys': pub}.items():
            ET.SubElement(section, '{' + namespace + '}Property',
                          {'{' + namespace + '}key': key, '{' + namespace + '}value': value})
        settings.update({'guestinfo.metadata': encode(metadata), 'guestinfo.metadata.encoding': 'base64',
                         'guestinfo.userdata': encode(user), 'guestinfo.userdata.encoding': 'base64',
                         'guestinfo.ovfEnv': ET.tostring(environment, encoding='unicode').replace('"', '|22')})
        settings.update({'ide1:0.present': 'TRUE', 'ide1:0.deviceType': 'cdrom-image',
                         'ide1:0.startConnected': 'TRUE', 'ide1:0.clientDevice': 'FALSE',
                         'ide1:0.autodetect': 'FALSE', 'serial0.present': 'TRUE',
                         'serial0.fileType': 'file', 'serial0.startConnected': 'TRUE',
                         'ethernet0.present': 'TRUE', 'ethernet0.connectionType': 'nat',
                         'ethernet0.startConnected': 'TRUE', 'ethernet1.present': 'FALSE',
                         'vmci0.present': 'TRUE', 'msg.autoAnswer': 'TRUE'})
    original = vmx.read_text(encoding='utf-8-sig').splitlines()
    replace = {key.lower() for key in settings}
    keep = [line for line in original if line.split('=', 1)[0].strip().lower() not in replace
            and not re.match(r'sharedFolder\d+\.', line, re.I)]
    vmx.write_text('\n'.join(keep + [f'{key} = "{value}"' for key, value in settings.items()]) + '\n', encoding='utf-8')
    print(json.dumps({'vmx': str(vmx), 'initialized': args.initialize,
                      'shares': {name: str(path) for name, path, _ in shares}}, indent=2))


if __name__ == '__main__':
    main()
