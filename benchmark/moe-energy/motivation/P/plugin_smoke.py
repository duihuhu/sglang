"""Check the current fork's dynamic factory, misses, prefix semantics and restart."""
import json
import mmap
from pathlib import Path
import tempfile
import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory

if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent/"results") as td:
        extra=dict(backend_name="lmcache_fs",module_path="hicache_lmcache_fs",
                   class_name="LMCacheHiCacheFS",cache_dir=td,layout_id="qwen-bf16-512-v1")
        c=HiCacheStorageConfig(0,1,0,1,0,1,False,False,True,"Qwen3-30B-A3B",extra_config=extra)
        make=lambda:StorageBackendFactory.create_backend("dynamic",c,None)
        tensors=[torch.frombuffer(mmap.mmap(-1,48*2**20),dtype=torch.uint8) for _ in range(2)]
        for i,t in enumerate(tensors):t.fill_(71+i)
        a=make();assert not a.exists("a") and a.batch_set(["a","b"],tensors);a.close()
        b=make();assert b.batch_exists(["a","b","missing","a"])==2
        for t in tensors:t.zero_()
        out=b.batch_get(["b","a"],tensors)
        assert all(torch.all(t==72-i) for i,t in enumerate(out))
        b.close();print(json.dumps(dict(status="verified",pages=2,bytes_per_page=48*2**20,reopen=True)))
