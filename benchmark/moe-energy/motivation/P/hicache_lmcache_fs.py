"""SGLang dynamic HiCache backend for standard attention, TP1, with LMCache FS L2."""
import hashlib
import mmap
from pathlib import Path
import shutil
from threading import Lock
import time
from types import SimpleNamespace
import torch
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2Adapter,FSL2AdapterConfig
from sglang.srt.mem_cache.hicache_storage import HiCacheStorage


def wait(query):
    deadline=time.monotonic()+120
    while (result:=query()) is None:
        if time.monotonic()>deadline:raise TimeoutError("LMCache FS task")
        time.sleep(.0002)
    return result


class LMCacheHiCacheFS(HiCacheStorage):
    def __init__(self,storage_config,kwargs=None):
        c=storage_config;extra=c.extra_config
        if c.tp_size!=1 or c.pp_size!=1 or c.attn_cp_size!=1 or c.is_mla_model or extra.get("interface_v1"):
            raise ValueError("This adapter targets TP1 standard-attention generic HiCache pages")
        self.root=Path(extra["cache_dir"])
        self.root.mkdir(parents=True,exist_ok=True)
        self.name=str(c.model_name)+":"+extra["layout_id"]
        self.fs=FSL2Adapter(FSL2AdapterConfig(str(self.root),use_odirect=True))
        self.lock=Lock()
    def key(self,k):
        h=hashlib.sha256((self.name+"\0"+str(k)).encode()).digest()
        return ObjectKey(chunk_hash=h,model_name="hicache",kv_rank=0)
    @staticmethod
    def obj(t):
        if t.device.type!="cpu" or not t.is_contiguous():raise ValueError("Expected contiguous CPU staging page")
        return SimpleNamespace(byte_array=memoryview(t.view(torch.uint8).numpy()).cast("B"))
    @staticmethod
    def aligned(t,writing):
        n=t.numel()*t.element_size()
        if t.device.type!="cpu" or n%4096:raise ValueError("Expected whole 4 KiB CPU pages")
        if t.is_contiguous() and t.data_ptr()%4096==0:return t
        buf=torch.frombuffer(mmap.mmap(-1,n),dtype=t.dtype).view(t.shape)
        if writing:buf.copy_(t)
        return buf
    def batch_exists(self,keys,extra_info=None):
        if not keys:return 0
        ks=[self.key(k) for k in keys]
        task=self.fs.submit_lookup_and_lock_task(ks,{})
        result=wait(lambda:self.fs.query_lookup_and_lock_result(task))
        self.fs.submit_unlock([k for i,k in enumerate(ks) if result.test(i)])
        return next((i for i in range(len(ks)) if not result.test(i)),len(ks))
    def exists(self,key):return bool(self.batch_exists([key]))
    def batch_set(self,keys,values=None,target_locations=None,target_sizes=None):
        if not keys:return True
        assert len(keys)==len(values)
        pages=[self.aligned(t,True) for t in values]
        n=sum(t.numel()*t.element_size() for t in pages)
        with self.lock:
            if shutil.disk_usage(self.root).free<n+8*2**30:return False
            task=self.fs.submit_store_task([self.key(k) for k in keys],[self.obj(t) for t in pages])
            result=wait(lambda:self.fs.pop_completed_store_tasks().get(task))
            return result.is_successful()
    def set(self,key,value=None,target_location=None,target_sizes=None):
        return self.batch_set([key],[value])
    def batch_get(self,keys,target_locations=None,target_sizes=None):
        if not keys:return []
        assert len(keys)==len(target_locations)
        pages=[self.aligned(t,False) for t in target_locations]
        task=self.fs.submit_load_task([self.key(k) for k in keys],[self.obj(t) for t in pages])
        result=wait(lambda:self.fs.query_load_result(task))
        out=[]
        for i,(p,dest) in enumerate(zip(pages,target_locations)):
            if result.test(i):
                if p is not dest:dest.copy_(p)
                out.append(dest)
            else:out.append(None)
        return out
    def get(self,key,target_location=None,target_sizes=None):
        return self.batch_get([key],[target_location])[0]
    def close(self):self.fs.close()
