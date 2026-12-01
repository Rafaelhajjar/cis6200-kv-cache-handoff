"""Only this campaign's declared external artifact namespace is accessible."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

def require(value,message):
    if not value:raise ValueError(message)

class HashWriter:
    def __init__(self,stream,max_bytes=None):self.stream=stream;self.digest=hashlib.sha256();self.bytes=0;self.max_bytes=max_bytes
    def write(self,value):
        require(self.max_bytes is None or self.bytes+len(value)<=self.max_bytes,'External artifact cap reached')
        n=self.stream.write(value);require(n==len(value),'Incomplete artifact write')
        self.digest.update(value);self.bytes+=n;return n
    def flush(self):self.stream.flush()
    def tell(self):return self.bytes

class ArtifactStore:
    def __init__(self,spec):
        self.spec=spec;self.root=Path(spec['root']);mount=Path(spec['mount'])
        require(self.root.is_absolute() and self.root.parent==mount,'Unexpected artifact namespace')
        require(mount.is_dir() and os.stat(mount).st_dev==spec['mount_device'],'Mounted artifact volume changed')
        require(self.root.is_dir() and not self.root.is_symlink(),'Artifact root absent or a symlink')
        owner=json.loads((self.root/'OWNER.json').read_text())
        require(owner['token']==spec['token'] and owner['campaign']==spec['campaign'],'Artifact ownership mismatch')
    def path(self,relative):
        p=Path(relative);require(not p.is_absolute() and '..' not in p.parts and p.parts,'Unsafe artifact path')
        result=self.root/p
        require(result.resolve().is_relative_to(self.root.resolve()),'Artifact symlink escapes namespace')
        return result
    def check(self,extra=0):
        require(os.stat(self.root.parent).st_dev==self.spec['mount_device'],'Artifact volume disappeared')
        require(shutil.disk_usage(self.root).free-extra>=self.spec['reserve_bytes'],'External artifact reserve reached')
        total=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        require(total+extra<=self.spec.get('cap_bytes',2**63),'External artifact namespace cap reached')
        return total
    def save(self,relative,payload,torch):
        used=self.check();p=self.path(relative);require(not p.exists(),'Immutable artifact already exists')
        p.parent.mkdir(parents=True,exist_ok=True);temporary=p.with_suffix(p.suffix+'.tmp')
        require(not temporary.exists(),'Partial artifact exists; preserve before retry')
        started=time.perf_counter()
        with temporary.open('xb') as stream:
            allowance=min(self.spec.get('cap_bytes',2**63)-used,shutil.disk_usage(self.root).free-self.spec['reserve_bytes'])
            writer=HashWriter(stream,allowance);torch.save(payload,writer);writer.flush();os.fsync(stream.fileno())
            digest,size=writer.digest.hexdigest(),writer.bytes
        temporary.replace(p);require(p.stat().st_size==size,'Artifact size differs after save')
        self.check();return {'storage':'declared_external_artifact','relative':str(relative),'sha256':digest,'bytes':size,
                           'mtime_ns':p.stat().st_mtime_ns,'write_seconds':time.perf_counter()-started}
    def verify(self,ref,deep=False):
        require(ref['storage']=='declared_external_artifact','Wrong artifact reference')
        p=self.path(ref['relative']);stat=p.stat()
        require(stat.st_size==ref['bytes'] and stat.st_mtime_ns==ref['mtime_ns'],'Frozen external artifact metadata changed')
        if deep:
            h=hashlib.sha256()
            with p.open('rb') as f:
                for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
            require(h.hexdigest()==ref['sha256'],'External artifact hash changed')
        return p
    def load(self,ref,torch,deep=False,mmap=True):
        p=self.verify(ref,deep)
        return torch.load(p,map_location='cpu',weights_only=True,mmap=mmap)

